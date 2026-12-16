# 🚀 LLMs, SLMs, RAG e Busca Vetorial Aplicados à Geração e Ranqueamento de Títulos Virais para YouTube

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11.9-blue?logo=python&logoColor=white" alt="Python Version" />
  <img src="https://img.shields.io/badge/FAISS-FLAT%20%7C%20IVF%20%7C%20HNSW-0467DF" alt="FAISS" />
  <img src="https://img.shields.io/badge/Gemini%203.x-Cloud%20LLM-4285F4?logo=google&logoColor=white" alt="Gemini 3.x" />
  <img src="https://img.shields.io/badge/Qwen2.5--1.5B-Local%20SLM%20CPU-6E40C9" alt="Qwen2.5-1.5B" />
  <img src="https://img.shields.io/badge/HuggingFace-PleIAs%2FYouTube--Commons-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/UFRN-DCA3606-navy" alt="UFRN" />
  <img src="https://img.shields.io/badge/Status-100%25%20Conclu%C3%ADdo-success" alt="Status" />
</p>

Projeto de inteligência artificial aplicada a Processamento de Linguagem Natural (PLN), Busca Vetorial e Geração Aumentada por Recuperação (*Retrieval-Augmented Generation* — RAG), desenvolvido para a disciplina **DCA3606 — Inteligência Artificial** no Departamento de Engenharia de Computação e Automação (DCA) da Universidade Federal do Rio Grande do Norte (UFRN).

* **Docente:** Prof. Marcelo A. C. Fernandes
* **Discente:** Jacson Arruda Ribeiro
* **Software em Produção Relacionado:** **Shorts Factory AI** ([shortsfactory.ia.br](https://shortsfactory.ia.br))
* **Dataset Público:** [`PleIAs/YouTube-Commons`](https://huggingface.co/datasets/PleIAs/YouTube-Commons) (`cctube_0.parquet`, licença CC-BY-4.0)
* **Entregáveis Principais:** [`report/main.pdf`](report/main.pdf) (Relatório LaTeX, 9 páginas) | [`Fundamentacao_Teorica.md`](Fundamentacao_Teorica.md) (45 Questões de Defesa)

<p align="center">
  <a href="https://drive.google.com/file/d/147kOc-WFq0Vb2uR80Q2TSbfPUL8ePTJt/view?usp=sharing" target="_blank">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Assistir%20V%C3%ADdeo%20de%20Apresenta%C3%A7%C3%A3o%20(4--5%20min)-Google%20Drive-FF0000?style=for-the-badge&logo=googledrive&logoColor=white" alt="Assistir Vídeo de Apresentação" />
  </a>
</p>

---

## 🎯 Visão Geral do Projeto

Este repositório implementa um benchmark acadêmico reprodutível conectando o fluxo real de produção do **Shorts Factory AI** ([shortsfactory.ia.br](https://shortsfactory.ia.br)) — onde a transcrição da narração do vídeo serve como *query* para recuperar títulos de referência e gerar alternativas de alto CTR — a uma avaliação científica rigorosa:

1. **Índices Vetoriais FAISS:** Comparação controlada entre busca exata (`IndexFlatIP`), particionamento invertido (`IndexIVFFlat`) e grafos hierárquicos (`IndexHNSWFlat`) sobre embeddings multilíngues de 768 dimensões (`Xenova/paraphrase-multilingual-mpnet-base-v2`).
2. **Granularidade & Chunking:** Confronto entre indexação por título isolado (*Title-Only*), *Chunks 64w* (sobreposição de 16 palavras) e *Chunks 160w* (sobreposição de 32 palavras), medindo o impacto do limite de 128 *tokens* do *encoder*.
3. **Estratégias de Recuperação (7 Ablações):** Busca densa, fusão híbrida léxico-semântica (**BM25 + RRF**), diversificação (**MMR**, $\lambda = 0{,}6$) e balanceamento pelos **5 arquétipos virais** (*Curiosidade e Mistério*, *Autoridade e Guia Prático*, *Urgência e Alerta*, *Lista e Estrutura Numerada*, *História e Transformação Pessoal*).
4. **LLM em Nuvem vs. SLM Local Quantizado (120 Gerações Pareadas):** Comparação pareada em $N=15$ vídeos entre **`gemini-3.8-flash`** (nuvem) e **`Qwen2.5-1.5B-Instruct Q4_K_M`** (CPU local `AMD A8-5500B`), avaliada por Bootstrap IC 95%, Teste de Wilcoxon ($\alpha=0{,}05$), Fronteira de Pareto e **LLM-as-a-Judge com Position-Swap**.

### 🔬 Protocolo Científico Estrito (Prevenção de *Data Leakage*)
* **Funil de Filtragem:** `49.967` registros brutos $\rightarrow$ `5.312` vídeos nativos (`pt`/`en`) $\rightarrow$ `2.967` vídeos deduplicados.
* **Split Disjunto por `video_id`:** **450** vídeos no Corpus, **100** no Teste de Recuperação (`16` com canal-irmão no Corpus) e **40** no Teste de Geração (`15` sorteados para geração pareada) — **0 sobreposições**.
* **Distribuição dos 5 Arquétipos no Corpus (450 vídeos):** `128 / 101 / 94 / 77 / 50`.

| Granularidade | Vetores Indexados | Tempo de Ingestão (CPU) | Taxa de Truncamento (128 tokens) |
| :--- | :---: | :---: | :---: |
| **`Title-Only`** | 450 | 109,99 s | **0,00%** |
| **`Chunks 64w`** | 1.350 | 816,99 s | **0,00%** |
| **`Chunks 160w`** | 895 | 1.178,49 s | **95,75%** |

---

## 📊 Síntese Comparativa de Desempenho

### 1. Experimento 1 — Benchmark FAISS (`chunks_64`, 1.350 vetores, 768d)

| Configuração FAISS | Recall@5 | MRR@5 | Latência P50 (ms) | QPS | Memória (KB) | Veredito |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FLAT` (Exato)** | 1,000 | 1,000 | 0,765 | 1.219,5 | 4.050,0 | Linha de base exata. |
| **`IVF(nlist=16,nprobe=4)`** | 0,870 | 0,910 | 0,190 | 4.874,9 | 4.108,8 | Boa aceleração com perda moderada. |
| **`IVF(nlist=16,nprobe=8)`** | 0,970 | 0,990 | 0,448 | 2.053,4 | 4.108,8 | Equilíbrio intermediário. |
| **`IVF(nlist=32,nprobe=4)`** | 0,838 | 0,920 | **0,155** | **5.556,8** | 4.156,9 | ⚡ **4,9x mais rápido**, menor recall. |
| **`HNSW(M=16,efS=32)`** | **0,996** | **1,000** | 0,253 | 3.827,1 | 4.239,6 | 🏆 **Campeão Pareto:** **3,0x speedup** com 99,6% recall. |
| **`HNSW(M=16,efS=64)`** | 1,000 | 1,000 | 0,390 | 2.137,4 | 4.239,6 | Recall perfeito em 0,39 ms. |

### 2. Experimento 2 — Ablação de 7 Estratégias de Recuperação (100 queries)

| Estratégia de Recuperação | CosSim@5 | nDCG@5 | SameChannel@5 | ILD@5 | Arquétipos@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1_title_only_dense`** | **0,3144** | **0,7120** | 0,3125 | 0,6830 | 2,68 |
| **`2_chunks_64_dense`** | 0,2371 | 0,5408 | 0,3125 | 0,8046 | 3,12 |
| **`3_chunks_160_dense`** | 0,2503 | 0,5623 | 0,5000 | 0,7936 | 3,01 |
| **`4_title_only_hybrid_rrf`** | 0,2402 | 0,5507 | 0,2500 | 0,7939 | 3,00 |
| **`5_chunks_64_hybrid_rrf`** | 0,2183 | 0,4987 | **0,5625** | **0,8374** | 2,98 |
| **`6_chunks_64_hybrid_rrf_mmr`** | 0,2677 | 0,6243 | 0,3750 | 0,7944 | 3,00 |
| **`7_chunks_64_hybrid_rrf_mmr_5arch`** | 0,2447 | 0,5849 | 0,3125 | 0,8184 | **4,26** |

### 3. Experimentos 3 e 4 — Geração Cloud vs. SLM Local ($N=15$ vídeos, Bootstrap IC 95%)

| Backend | Ablação | JSON Valid | P50 (ms) | CosSim GT | ILD | Arq. | Len. ($\le 70$c) | Qualidade Composta [IC 95%] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cloud_gemini` | `dense_rag` | 100,0% | **1.860,3** | **0,5819** | 0,3236 | 2,33 | 100,0% | 0,5779 [0,530–0,617] ★ |
| `cloud_gemini` | `full_5arch` | 100,0% | 2.245,4 | 0,4600 | **0,5316** | **2,47** | 100,0% | **0,5926** [0,560–0,620] ★ |
| `cloud_gemini` | `hybrid_mmr` | 100,0% | 1.862,6 | 0,5677 | 0,3619 | 2,13 | 100,0% | 0,5745 [0,531–0,609] |
| `cloud_gemini` | `zero_shot` | 100,0% | 2.094,9 | 0,5666 | 0,3676 | 2,07 | 100,0% | 0,5729 [0,533–0,603] |
| `local_slm_qwen1.5b` | `dense_rag` | 100,0% | 27.200,6 | 0,4788 | 0,3456 | 2,00 | 86,7% | 0,5073 [0,459–0,553] |
| `local_slm_qwen1.5b` | `full_5arch` | 100,0% | 39.316,7 | 0,4320 | 0,4400 | 2,27 | **40,0%** | 0,4319 [0,363–0,496] |
| `local_slm_qwen1.5b` | `hybrid_mmr` | 100,0% | 26.124,5 | 0,4466 | 0,4280 | 2,13 | 86,7% | 0,5220 [0,471–0,572] |
| `local_slm_qwen1.5b` | `zero_shot` | 100,0% | 50.433,0 | 0,5012 | 0,3589 | 2,13 | 86,7% | 0,5238 [0,479–0,564] |

> ★ = Configurações **Pareto-ótimas**. **Wilcoxon ($\alpha=0{,}05$):** `cloud_full_5arch` vs. `zero_shot` elevou `ILD` em **+0,1641** ($p=0{,}000427$) e `unique_archetypes` em **+0,4000** ($p=0{,}033895$).  
> **LLM-as-a-Judge (`Position-Swap`, $N=10$ pares):** **100,0% de consistência posicional**; `zero_shot` venceu `full_5arch` por **9–1** (`8,12` vs. `6,05`) devido ao ruído *cross-domain* do corpus reduzido.

---

## 📈 Prova Visual dos Resultados

### 1. Fronteira de Pareto FAISS (`chunks_64`)
<p align="center">
  <img src="report/figures/fig1_faiss_pareto.png" width="90%" alt="Fronteira de Pareto FAISS" />
</p>

### 2. Ablação das 7 Estratégias de Recuperação
<p align="center">
  <img src="report/figures/fig2_retrieval_ablation.png" width="92%" alt="Ablação de Recuperação" />
</p>

### 3. Trade-off Qualidade Composta vs. Latência P50 (Cloud LLM vs. Local SLM)
<p align="center">
  <img src="report/figures/fig3_cloud_vs_slm_tradeoff.png" width="90%" alt="Cloud vs SLM Trade-off" />
</p>

### 4. Métricas de Geração com Intervalos de Confiança Bootstrap (95%)
<p align="center">
  <img src="report/figures/fig4_generation_metrics_ci.png" width="92%" alt="Métricas com IC 95%" />
</p>

### 5. Avaliação Cega LLM-as-a-Judge (`Position-Swap`)
<p align="center">
  <img src="report/figures/fig5_judge_winrate.png" width="85%" alt="LLM-as-a-Judge Position-Swap" />
</p>

---

## 💡 Principais Descobertas Científicas e Engenharia Low-Level

1. **Speedup de $3{,}0\times$ com `HNSW`:** Em `chunks_64`, `HNSW(M=16,efS=32)` preserva `0,996` de `Recall@5` reduzindo a latência P50 de `0,765 ms` (`FLAT`) para `0,253 ms`.
2. **Impacto Crítico do Limite de 128 Tokens:** `Chunks 160w` sofreu **95,75% de truncamento**, enquanto `Chunks 64w` teve **0,00%** e processou `1.350` vetores em menos tempo (`816,99 s` vs. `1.178,49 s`).
3. **Orçamento Compartilhado de *Thinking Tokens* (Gemini 3.x):** Com `max_output_tokens=512`, o raciocínio interno truncava o JSON (`0%` válido). Definir `thinking_budget: 0` e `max_output_tokens: 2048` elevou a validade para **100,0%**.
4. **Incompatibilidade `AVX2` vs. `AVX1` (`0xc000001d`):** Na CPU legada `AMD A8-5500B` (sem `AVX2`), `llama-cpp-python` falhava com `STATUS_ILLEGAL_INSTRUCTION`. A solução foi executar o binário oficial `llama-server.exe` (`build b13350`, seguro para `AVX1`) via HTTP local (`127.0.0.1:8089`).
5. **Saturação de Instruções no SLM:** Sob o prompt complexo `full_5arch`, o `Qwen2.5-1.5B` caiu de **86,7%** para **40,0%** de conformidade de tamanho ($\le 70$ caracteres).
6. **Ruído *Cross-Domain* no RAG:** O placar **9–1** do `zero_shot` no juiz cego demonstra empiricamente que RAG sem filtro de nicho prejudica vídeos técnicos específicos, validando a filtragem por canal/nicho usada no **Shorts Factory AI**.

---

## 📁 Estrutura do Repositório

```text
ufrn-dca3606-rag-busca-vetorial-youtube/
├── config/
│   └── experiment_config.yaml        # Hiperparâmetros, seeds e modelos
├── data/
│   ├── processed/                    # Corpus (450), Teste-Ret (100), Teste-Gen (40) e embeddings
│   └── results/                      # CSVs/JSONLs brutos (Exp 1–4, Wilcoxon, Bootstrap, Judge)
├── experiments/
│   ├── 00_smoke_test.py              # Validação de ambiente, ONNX e FAISS
│   ├── 01_prepare_data.py            # Download, limpeza anti-leakage e chunking
│   ├── 02_benchmark_faiss.py         # Exp 1 (FAISS) e Exp 2 (7 estratégias)
│   ├── 03_run_generation.py          # Exp 3 (120 gerações pareadas Cloud vs. SLM)
│   ├── 04_evaluate_judge.py          # Exp 4 (Métricas, Wilcoxon, Bootstrap, Position-Swap Judge)
│   └── 05_generate_plots.py          # Geração das 5 figuras em 300 DPI
├── report/
│   ├── figures/                      # fig1_faiss_pareto.png ... fig5_judge_winrate.png
│   ├── main.tex                      # Código-fonte LaTeX
│   └── main.pdf                      # Relatório final compilado (9 páginas)
├── src/
│   ├── data_loader.py                # Funil PleIAs/YouTube-Commons + split disjunto
│   ├── chunker.py                    # Janelas deslizantes (64w / 160w) + rotulagem ANCHORS
│   ├── embeddings.py                 # Wrapper FastEmbed ONNX (768d, L2-norm)
│   ├── vector_index.py               # FAISS (FLAT/IVF/HNSW) + BM25 RRF + MMR
│   ├── llm_client.py                 # Gemini 3.x (google-genai) + llama-server.exe HTTP
│   ├── rag_pipeline.py               # 4 ablações (zero_shot, dense_rag, hybrid_mmr, full_5arch)
│   ├── evaluator.py                  # Métricas automáticas + LLM-as-a-Judge Position-Swap
│   └── stats_analysis.py             # Wilcoxon, Bootstrap IC 95% e Fronteira de Pareto
├── Fundamentacao_Teorica.md          # Teoria completa + 45 questões de defesa
├── requirements.txt
└── README.md
```

---

## 🚀 Como Reproduzir o Projeto

```powershell
# 1. Clonar repositório e criar ambiente Python 3.11
git clone https://github.com/Jacsonrn/ufrn-dca3606-rag-busca-vetorial-youtube.git
cd ufrn-dca3606-rag-busca-vetorial-youtube
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configurar chave Gemini em key.env (ignorado pelo Git) e cache curto ONNX (evita MAX_PATH)
Copy-Item .env.example key.env
$env:FASTEMBED_CACHE_DIR = "C:\fastembed_cache"

# 3. Executar pipeline experimental completo
python experiments/00_smoke_test.py
python experiments/01_prepare_data.py
python experiments/02_benchmark_faiss.py
python experiments/03_run_generation.py
python experiments/04_evaluate_judge.py --judge-limit 10
python experiments/05_generate_plots.py

# 4. Recompilar relatório LaTeX -> PDF (MiKTeX)
Set-Location report
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## 🗺️ Roadmap de Desenvolvimento

- [x] **Fase 1:** Setup do repositório isolado, Python 3.11.9, smoke test ONNX + FAISS.
- [x] **Fase 2:** Engenharia do dataset `PleIAs/YouTube-Commons`, split anti-leakage (`450 / 100 / 40`) e embeddings (`Title-Only`, `Chunks 64w`, `Chunks 160w`).
- [x] **Fase 3:** Benchmark FAISS (`FLAT` vs. `IVF` vs. `HNSW`), 7 estratégias de recuperação e 120 gerações pareadas (`gemini-3.8-flash` vs. `Qwen2.5-1.5B`).
- [x] **Fase 4:** Avaliação automática, Wilcoxon ($\alpha=0{,}05$), Bootstrap IC 95%, Fronteira de Pareto, *LLM-as-a-Judge* (*Position-Swap*) e 5 figuras em 300 DPI.
- [x] **Fase 5:** Relatório LaTeX/PDF (`9` páginas), vídeo de apresentação (4–5 min), `Fundamentacao_Teorica.md` (45 questões) e `README.md`.

---

## 👨‍💻 Autor

**Jacson Arruda Ribeiro**  
Universidade Federal do Rio Grande do Norte (UFRN) — Departamento de Engenharia de Computação e Automação (DCA)  
Discente em Engenharia de Computação | Criador do **Shorts Factory AI** ([shortsfactory.ia.br](https://shortsfactory.ia.br))
