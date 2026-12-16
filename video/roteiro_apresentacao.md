# Roteiro de Apresentação — Trabalho 3ª Unidade (DCA3606 / UFRN)

**Duração Alvo:** 4 minutos e 30 segundos (270 segundos — faixa 4–5 min)  
**Formato:** Captura de tela (VS Code / PDF / Gráficos / Terminal) com narração direta  
**Autor:** Jacson Arruda Ribeiro (100% individual)

---

## 0:00 – 0:30 | 1. Problema & Conexão com Produção (Shorts Factory AI)
- **Tela:** `README.md` e diagrama/resumo do `report/main.pdf` (Seção 1).
- **Fala:**  
  "Olá! Eu sou Jacson Arruda Ribeiro, e este é o projeto da 3ª Unidade de Inteligência Artificial (DCA3606/UFRN). O trabalho investiga **LLMs, SLMs, RAG e Busca Vetorial aplicados à geração e ranqueamento de títulos virais para YouTube**. Ele nasce de uma necessidade real do meu software em produção, o **Shorts Factory AI** (`shortsfactory.ia.br`), que usa a transcrição da narração do vídeo para buscar títulos de referência e gerar alternativas de alto CTR. Aqui, transformamos esse fluxo em um benchmark acadêmico reprodutível."

## 0:30 – 1:05 | 2. Dataset Público (`PleIAs/YouTube-Commons`) & Protocolo Anti-Leakage
- **Tela:** `src/data_loader.py` e Tabela 1 do `report/main.pdf`.
- **Fala:**  
  "Para garantir 100% de reprodutibilidade sem cotas privadas da YouTube API, usamos o dataset público `PleIAs/YouTube-Commons`. Aplicamos um funil estrito anti-vazamento: de 49.967 registros brutos, filtramos 5.312 nativos e deduplicamos 2.967 vídeos. Fizemos um split disjunto por `video_id`: 450 vídeos no Corpus, 100 no Teste de Recuperação e 40 no Teste de Geração — com **zero sobreposição**. Além disso, rotulamos os títulos nos 5 arquétipos virais de produção e medimos o truncamento do encoder de 128 tokens: `Chunks 64w` teve **0% de truncamento** (1.350 vetores), enquanto `Chunks 160w` truncou **95,75%**."

## 1:05 – 1:45 | 3. Arquitetura FAISS + Estratégias de Recuperação (Exp 1 e Exp 2)
- **Tela:** `report/figures/fig1_faiss_pareto.png` e `report/figures/fig2_retrieval_ablation.png`.
- **Fala:**  
  "No Experimento 1, comparamos três índices FAISS sobre `chunks_64`. O `HNSW(M=16, efS=32)` atingiu **0,996 de Recall@5** com **0,253 ms** de latência P50 — um **speedup de 3,0x** sobre a busca exata `FLAT`. Já o `IVF(nlist=32, nprobe=4)` chegou a **4,9x** de speedup, mas com queda de recall para 0,838.  
  No Experimento 2, avaliamos 7 estratégias de recuperação em 100 queries. O `Title-Only Dense` teve o maior `nDCG@5` (0,7120), enquanto o híbrido `BM25+RRF` elevou o acerto em canais-irmãos para 0,5625 e o `full_5arch` maximizou a cobertura para **4,26 arquétipos** por consulta."

## 1:45 – 2:25 | 4. Nuvem (`gemini-3.8-flash`) vs. SLM Local (`Qwen2.5-1.5B`)
- **Tela:** `report/figures/fig3_cloud_vs_slm_tradeoff.png` e `report/figures/fig4_generation_metrics_ci.png`.
- **Fala:**  
  "Nos Experimentos 3 e 4, realizamos 120 gerações pareadas em 15 vídeos comparando o `gemini-3.8-flash` em nuvem contra o `Qwen2.5-1.5B-Instruct` quantizado (`Q4_K_M`) rodando localmente em CPU. Ambos atingiram **100% de JSON válido**. Porém, na Fronteira de Pareto, apenas o Gemini (`dense_rag` e `full_5arch`) foi ótimo: 1,86s a 2,25s de latência contra 26s a 50s do SLM local. Pelo teste pareado de Wilcoxon ($\alpha=0{,}05$), o `full_5arch` na nuvem aumentou significativamente a diversidade (`ILD +0,1641`, $p=0{,}000427$)."

## 2:25 – 3:05 | 5. Avaliação Qualitativa Honesta: LLM-as-a-Judge (`Position-Swap`)
- **Tela:** `report/figures/fig5_judge_winrate.png`.
- **Fala:**  
  "Na avaliação cega `LLM-as-a-Judge` com `Position-Swap` em 10 pares, tivemos **100% de consistência posicional** e um resultado científico muito interessante: o `zero_shot` venceu o `full_5arch` por **9 a 1** (nota 8,12 contra 6,05). Por quê? Porque em um corpus pequeno e multidomínio de 450 vídeos, o RAG sem filtro de nicho injeta ruído temático. Em vídeos técnicos como *'Subaru STI EJ25 build part 8'*, o juiz prefere a fidelidade literal do `zero_shot` à diversidade forçada. Isso comprova empiricamente a necessidade de filtragem por nicho que usamos em produção."

## 3:05 – 3:50 | 6. Engenharia Low-Level & Desafios Reais
- **Tela:** `src/llm_client.py` e terminal/logs rápidos.
- **Fala:**  
  "Na engenharia do projeto, enfrentamos três desafios reais de baixo nível:  
  1. No Gemini 3.x, o orçamento compartilhado de *thinking tokens* truncava o JSON; zerando `thinking_budget` e subindo `max_output_tokens` para 2048, fomos de **0% para 100%** de JSON válido.  
  2. Na nossa CPU `AMD A8-5500B` (que só tem `AVX1` e não `AVX2`), o `llama-cpp-python` falhava com erro `0xc000001d` (`ILLEGAL_INSTRUCTION`). Resolvemos usando o binário oficial `llama-server.exe` b13350 seguro para AVX1 via HTTP local.  
  3. No SLM local, observamos **saturação de instruções**: no modo complexo `full_5arch`, a conformidade de tamanho ($\le 70$ chars) caiu de **86,7% para 40,0%**."

## 3:50 – 4:30 | 7. Walkthrough do Repositório & Conclusão
- **Tela:** Estrutura de pastas no VS Code (`src/`, `experiments/`, `report/main.pdf`, `Fundamentacao_Teorica.md`).
- **Fala:**  
  "Todo o código, dados processados, scripts de benchmark, gráficos em 300 DPI, a `Fundamentacao_Teorica.md` com 45 questões de revisão e o relatório final em LaTeX estão organizados e reprodutíveis no repositório público do GitHub. Em resumo, entregamos um estudo completo que une busca vetorial, RAG híbrido, estatística não-paramétrica e engenharia de sistemas em hardware real. Muito obrigado!"
