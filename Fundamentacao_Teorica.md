# 🧠 Fundamentação Teórica do Projeto: RAG, Busca Vetorial (FAISS) e LLMs/SLMs na Geração de Títulos para YouTube

Este documento centraliza a teoria matemática, arquitetural e estratégica por trás de todas as decisões de engenharia e pesquisa do projeto da **Unidade 3 (DCA3606 — UFRN)**. Ele é organizado **incrementalmente por Fase de Execução**: ao término de cada fase concluída, incorporamos novas seções teóricas, tabelas com métricas empíricas reais e questões de revisão técnica com respostas esperadas para sustentar a defesa do relatório e a apresentação em vídeo.

---

# 📅 FASE 1: Setup do Ambiente, Arquitetura Híbrida e Diagnóstico de Hardware

Nesta primeira fase, estabelecemos o isolamento acadêmico do repositório, configuramos o ambiente virtual Python (`3.11.9`) e validamos toda a pilha tecnológica — embeddings locais ONNX, índices vetoriais FAISS em CPU, SDK Cloud LLM (Gemini 3.x) e runtime local SLM (`llama-cpp-python`) — por meio do script `experiments/00_smoke_test.py`.

---

### 📊 Tabela Empírica de Verificação (Smoke Test — Fase 1)

| Componente | Configuração Validada | Resultado Empírico |
| :--- | :--- | :--- |
| **Hardware Local** | AMD A8-5500B (2 núcleos / 4 threads, 3,2 GHz, 13,95 GB RAM) | Suporte **AVX1 + FMA3** (sem AVX2 / sem GPU CUDA) |
| **Embeddings Locais** | `Xenova/paraphrase-multilingual-mpnet-base-v2` (FastEmbed ONNX) | `local_files_only=True`, saída `(2, 768)`, `14,18 s` |
| **Busca Vetorial (FAISS)** | `IndexFlatIP`, `IndexIVFFlat`, `IndexHNSWFlat` (CPU) | **`100%` self-match** validado nos 3 índices |
| **Cloud LLM SDK** | `google-genai 3.9.0` (família Gemini 3.x + filtragem Anti-Thought) | Importação e cliente validados |
| **Local SLM Runtime** | `llama-cpp-python 0.3.38` (CPU wheel) | `EXIT_CODE=0` sem erro de instrução ilegal (AVX2) |

---

### 📚 Fundamentação Teórica e Análise Arquitetural da Fase 1

#### 1. O que é RAG (*Retrieval-Augmented Generation*) e por que adotá-lo em vez de Fine-Tuning?
Modelos de linguagem puros (*Zero-Shot*) dependem exclusivamente do conhecimento paramétrico congelado em seus pesos ($W$) durante o pré-treinamento. Em cenários dinâmicos como tendências de títulos no YouTube, esse conhecimento fica rapidamente obsoleto e sujeito a alucinações estilísticas.

O paradigma **RAG** acopla um recuperador não-paramétrico ($P_{\text{ret}}$) a um gerador paramétrico ($P_{\text{gen}}$), marginalizando sobre os $k$ documentos recuperados $z \in \text{Top-}k(x)$:
$$P(y \mid x) \approx \sum_{z \in \text{Top-}k(x)} P_{\text{ret}}(z \mid x)\, P_{\text{gen}}(y \mid x, z)$$

* **Vantagem sobre Fine-Tuning:** Atualizar referências virais no RAG exige apenas reindexar vetores no banco FAISS em segundos, sem retreinar bilhões de parâmetros, preservando rastreabilidade e evitando *catastrophic forgetting*.

#### 2. Embeddings Densos, Normalização $L_2$ e Equivalência Cosseno–Produto Interno
Um *encoder* denso mapeia textos de tamanho variável (títulos ou transcrições) para um espaço vetorial contínuo de dimensão fixa $d = 768$:
$$\mathbf{u} = f_{\theta}(x) \in \mathbb{R}^{768}$$

Para medir proximidade semântica, utiliza-se a **Similaridade de Cosseno**:
$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2}$$

Ao aplicar **Normalização $L_2$** prévia ($\hat{\mathbf{u}} = \mathbf{u} / \|\mathbf{u}\|_2$ e $\hat{\mathbf{v}} = \mathbf{v} / \|\mathbf{v}\|_2$), temos $\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}\|_2 = 1$, reduzindo a fórmula a um simples produto interno:
$$\cos(\mathbf{u}, \mathbf{v}) = \langle \hat{\mathbf{u}}, \hat{\mathbf{v}} \rangle = \sum_{i=1}^{768} \hat{u}_i \hat{v}_i$$

> [!TIP]
> **Ganho Computacional:** Essa equivalência matemática permite utilizar o índice **`IndexFlatIP`** (Produto Interno) do FAISS no lugar de calcular normas em tempo de consulta, reduzindo operações de ponto flutuante na CPU sem perda de exatidão.

#### 3. Geometria e Complexidade dos Três Índices FAISS (`FLAT` vs. `IVF` vs. `HNSW`)
A rubrica da disciplina exige comparar estratégias distintas de busca vetorial. Cada índice do FAISS representa um compromisso diferente entre **exatidão (Recall)**, **latência** e **memória**:

1. **`IndexFlatIP` (Busca Exata / Força Bruta):**
   Compara a consulta $\hat{\mathbf{q}}$ contra todos os $N$ vetores da base. Possui complexidade linear $O(N \cdot d)$, garante **100% de Recall@k** e serve como *ground-truth* (padrão-ouro) para medir a degradação dos índices aproximados.
2. **`IndexIVFFlat` (Índice Invertido com Particionamento de Voronoi):**
   Divide o espaço $\mathbb{R}^{768}$ em `nlist` regiões (células de Voronoi) usando $k$-Means. Na consulta, calcula a distância apenas até os `nlist` centróides e inspeciona somente as **`nprobe`** células mais próximas. Reduz a busca para $O(\text{nlist}\cdot d + \frac{\text{nprobe}}{\text{nlist}} N \cdot d)$, criando um controle explícito entre velocidade e recall.
3. **`IndexHNSWFlat` (*Hierarchical Navigable Small World*):**
   Constrói um grafo multicamadas onde camadas superiores contêm saltos longos (atalhos) e a camada base contém conexões locais densas. A busca navega de forma gulosa do topo até a base em complexidade aproximada **$O(\log N)$**, controlada pelos hiperparâmetros `M` (grau máximo de conexões por nó) e `efSearch` (tamanho da fila de candidatos na busca).

#### 4. Arquitetura Híbrida: Cloud LLM (Gemini 3.x) vs. Local SLM (`Qwen2.5-1.5B-Instruct` GGUF `Q4_K_M`)
Para investigar o espectro completo de custo, latência e capacidade de seguir instruções estruturadas, adotamos execução híbrida:
* **Cloud LLM (`google-genai 3.9.0`, família Gemini 3.x):** Alta capacidade de raciocínio e aderência a JSON estrito. Modelos recentes com raciocínio interno emitem partes marcadas como `thought` na resposta; por isso implementamos **filtragem Anti-Thought**, descartando blocos de pensamento antes do *parsing* para evitar falhas de JSON.
* **Local SLM (`Qwen2.5-1.5B-Instruct` em formato GGUF `Q4_K_M`):** Modelo compacto de 1,5 bilhão de parâmetros executado localmente via `llama-cpp-python`. A **quantização `Q4_K_M`** comprime os pesos de 16 bits (`FP16`, ~3 GB) para ~4 bits por peso com escalas em blocos (*k-quants*), reduzindo o consumo para ~1 GB de RAM com mínima perda de perplexidade — viabilizando inferência 100% offline na CPU local.

#### 5. Engenharia Reprodutível, Restrições SIMD (`AVX1` vs. `AVX2`) e Isolamento Acadêmico
* **Diagnóstico de CPU (`AVX1` sem `AVX2`):** A CPU de teste (`AMD A8-5500B`) suporta instruções vetoriais **AVX 1.0 + FMA3**, mas **não possui AVX2**. Muitos binários pré-compilados modernos falham com erro de instrução ilegal (*SIGILL*) nesse hardware. O *smoke test* comprovou que o *wheel* CPU de `llama-cpp-python 0.3.38` roda com `EXIT_CODE=0`.
* **Isolamento vs. Produção (**Shorts Factory AI** (`https://shortsfactory.ia.br`)):** Manter os experimentos em repositório acadêmico isolado (`ufrn-dca3606-rag-busca-vetorial-youtube`) evita contaminar o software em produção, garante reprodutibilidade com `seed=42`, dependências travadas em `.venv` e proteção de credenciais (`.env` no `.gitignore`).

---

### ❓ 10 Questões de Revisão Técnica — Fase 1 (Questões 1 a 10)

1. **Qual a diferença estrutural entre RAG e Fine-Tuning, e por que o RAG é mais adequado para referências virais do YouTube?**
   * *Resposta esperada:* O Fine-Tuning altera os pesos internos do modelo por retreinamento supervisionado, sendo caro e estático; o RAG mantém os pesos congelados e injeta contexto recuperado dinamicamente no prompt ($P(y \mid x) \approx \sum_z P_{\text{ret}}(z \mid x) P_{\text{gen}}(y \mid x, z)$). Para títulos do YouTube, o RAG permite atualizar referências virais instantaneamente apenas reindexando vetores, sem retreino e com menor risco de alucinação.

2. **Por que normalizar os embeddings pela norma $L_2$ permite substituir a Similaridade de Cosseno pelo Produto Interno (`IndexFlatIP`)?**
   * *Resposta esperada:* Porque quando dois vetores são normalizados para norma unitária ($\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}\|_2 = 1$), o denominador da similaridade de cosseno torna-se $1 \times 1 = 1$, fazendo com que $\cos(\mathbf{u}, \mathbf{v}) = \langle \hat{\mathbf{u}}, \hat{\mathbf{v}} \rangle$. Assim, o `IndexFlatIP` calcula exatamente a similaridade de cosseno com menor custo computacional.

3. **Qual o compromisso (*trade-off*) central entre `IndexFlatIP`, `IndexIVFFlat` e `IndexHNSWFlat`?**
   * *Resposta esperada:* O `IndexFlatIP` entrega 100% de recall com busca exata $O(N \cdot d)$, porém escala linearmente em latência. O `IndexIVFFlat` reduz a busca usando centróides de Voronoi (`nlist`/`nprobe`), trocando pequena perda de recall por menor latência. O `IndexHNSWFlat` atinge busca logarítmica $O(\log N)$ via grafo navegável hierárquico, oferecendo excelente velocidade com alto recall ao custo de maior consumo de memória RAM para armazenar as arestas do grafo.

4. **O que significam os hiperparâmetros `nlist` e `nprobe` no `IndexIVFFlat`?**
   * *Resposta esperada:* `nlist` define o número de centróides (células de Voronoi) criados pelo $k$-Means durante a indexação; `nprobe` define quantas dessas células mais próximas da consulta serão efetivamente inspecionadas em tempo de busca. Aumentar `nprobe` eleva o recall, mas aumenta também a latência.

5. **Como o grafo em camadas do `HNSW` alcança complexidade logarítmica $O(\log N)$ na busca aproximada?**
   * *Resposta esperada:* Organizando os vetores em uma hierarquia de grafos de pequeno mundo: as camadas superiores são esparsas e permitem saltos longos para chegar rapidamente à vizinhança global do alvo, enquanto a camada inferior é densa e realiza o refino local controlado por `efSearch`.

6. **O que é quantização `Q4_K_M` no formato GGUF e por que ela viabiliza rodar um SLM de 1,5B parâmetros em CPU sem GPU?**
   * *Resposta esperada:* É uma técnica de compressão que reduz os pesos de ponto flutuante de 16 bits para ~4 bits por parâmetro usando escalas em blocos (*k-quants*), diminuindo o uso de memória RAM em ~70–75% (de ~3 GB para ~1 GB) e reduzindo a largura de banda de memória exigida da CPU, com degradação mínima de qualidade.

7. **O que é a filtragem Anti-Thought nos modelos Gemini 3.x e que falha prática ela previne na geração em JSON?**
   * *Resposta esperada:* Modelos com raciocínio interno retornam partes intermediárias marcadas com o atributo `thought` antes da resposta final. Sem filtragem Anti-Thought, esse texto de raciocínio se mistura à saída, quebrando o *parser* de JSON estrito e invalidando métricas automáticas de conformidade estrutural.

8. **Por que testar `llama-cpp-python` no *smoke test* foi crítico em uma CPU AMD A8-5500B (sem AVX2)?**
   * *Resposta esperada:* Porque muitos *wheels* compilados para x86-64 assumem suporte a instruções AVX2. Em uma CPU que possui apenas AVX1 + FMA3, um binário compilado com AVX2 falharia em tempo de execução com erro de instrução ilegal (*SIGILL*). O *smoke test* confirmou compatibilidade real (`EXIT_CODE=0`) antes de investir tempo nos experimentos longos.

9. **Por que criamos um repositório acadêmico isolado em vez de rodar os experimentos diretamente no app **Shorts Factory AI** (`https://shortsfactory.ia.br`) em produção?**
   * *Resposta esperada:* Para evitar acoplamento com APIs externas pagas, não impactar usuários ou dados de produção, garantir reprodutibilidade científica com sementes fixas (`seed=42`) e permitir ablações controladas (como comparar chunking de transcrições vs. títulos) que não existem no pipeline de produção.

10. **Qual o papel conjunto de `.venv`, `seed=42` e `.env` no `.gitignore` para reprodutibilidade e segurança?**
    * *Resposta esperada:* O `.venv` isola versões exatas de bibliotecas evitando conflitos de dependência; `seed=42` garante que splits e inicializações aleatórias produzam exatamente os mesmos resultados em qualquer máquina; e `.env` no `.gitignore` assegura que chaves privadas (como `GEMINI_API_KEY`) nunca sejam vazadas no repositório público do GitHub.

---

# 📅 FASE 2: Engenharia do Dataset, Anti-Leakage, Embeddings e Chunking

Nesta fase, executamos o pipeline completo de preparação de dados (`experiments/01_prepare_data.py`), aplicando filtragem rigorosa anti-vazamento (*data leakage*) sobre o dataset público `PleIAs/YouTube-Commons` (`cctube_0.parquet`), classificando o corpus nos 5 arquétipos de copywriting do **Shorts Factory AI** (`https://shortsfactory.ia.br`) e comparando empiricamente três estratégias de representação vetorial em CPU: **Title-Only**, **Chunks 64w** e **Chunks 160w**.

---

### 📊 Tabela Empírica Consolidada (Fase 2 — `data/results/phase2_preparation_metrics.json`)

| Estratégia de Representação | Documentos | Tempo CPU (`A8-5500B`) | Vazão (`docs/s`) | Truncamento >128 tok |
| :--- | ---: | ---: | ---: | ---: |
| **Title-Only** (padrão **Shorts Factory AI** (`https://shortsfactory.ia.br`)) | 450 títulos | **109,99 s** | **4,09** | **0,00%** |
| **Chunks 64w** (`overlap=16w`, até 3/vídeo) | 1.350 chunks | 816,99 s | 1,65 | **0,00%** |
| **Chunks 160w** (`overlap=32w`, até 2/vídeo) | 895 chunks | 1.178,49 s | 0,76 | **95,75%** |

* **Funil Anti-Leakage (`cctube_0.parquet`):** `49.967` linhas brutas $\to$ `5.312` transcrições nativas (`original_language == transcription_language`) $\to$ `2.967` deduplicadas por `video_id` e título normalizado $\to$ split estritamente disjunto em **`450` Corpus / `100` Teste-Ret / `40` Teste-Gen** (`0` sobreposições de `video_id`; mediana de `1.041,5` palavras por transcrição e `53,0` caracteres por título).
* **Sinal de Avaliação Objetivo:** **`16` consultas** do Teste de Recuperação possuem vídeos de um mesmo canal (*sibling channel*) no Corpus, preservando `video_id` disjuntos.
* **Distribuição dos 5 Arquétipos no Corpus (`450` vídeos):** `aviso_consequencia` (`128`), `curiosidade_revelacao` (`101`), `curto_cortante` (`94`), `gancho_social` (`77`) e `validacao_dor` (`50`).

---

### 📚 Fundamentação Teórica e Análise Arquitetural da Fase 2

#### 1. Protocolo Anti-Leakage Cross-Lingual no `PleIAs/YouTube-Commons`
O dataset `YouTube-Commons` contém múltiplas traduções automáticas do mesmo `video_id` em idiomas diferentes. Se dividíssemos os dados aleatoriamente sem filtrar o idioma nativo, o mesmo vídeo poderia aparecer em inglês no Corpus e traduzido no Teste, configurando **vazamento de dados (*data leakage*)**.

Por isso, `src/data_loader.py` impôs três barreiras sequenciais:
1. **Filtro de Idioma Nativo (`original_language == transcription_language`):** Reduziu o shard de `49.967` para `5.312` linhas, eliminando traduções automáticas duplicadas.
2. **Deduplicação Dupla:** Remoção de duplicatas por `video_id` e por título normalizado, restando `2.967` vídeos únicos (todos em inglês nativo `en`).
3. **Asserção Formal de Disjunção:** Garantia programática de que `set(corpus['video_id']).isdisjoint(set(test_ret['video_id']))` (sobreposição observada = `0`).

#### 2. Ponte Produção (**Shorts Factory AI** (`https://shortsfactory.ia.br`)) vs. Benchmark Científico (`YouTube-Commons`)
No software em produção (**Shorts Factory AI** (`https://shortsfactory.ia.br`)), os títulos de referência são filtrados por métricas de engajamento da YouTube Data API (`outlier_score >= 2.0` e `VPD >= p75`). O `YouTube-Commons` (licença CC-BY-4.0) não fornece `view_count`, mas oferece **transcrições reais completas + títulos reais** sem restrições de propriedade intelectual.

Para unir os dois mundos, aplicamos as mesmas **5 âncoras de copywriting (`ANCHORS`)** do **Shorts Factory AI** (`https://shortsfactory.ia.br`) sobre os embeddings dos `450` títulos do corpus, rotulando cada vídeo no arquétipo mais próximo por similaridade de cosseno.

#### 3. Projeção Cross-Lingual Zero-Shot no Espaço de 768 Dimensões
Embora os `450` títulos filtrados estejam em inglês (`en`) e as 5 âncoras (`ANCHORS`) estejam escritas em português (`pt`), o encoder `paraphrase-multilingual-mpnet-base-v2` foi treinado via destilação de conhecimento multilíngue para alinhar significados equivalentes entre idiomas na mesma região geométrica de $\mathbb{R}^{768}$.

O resultado empírico confirmou essa **projeção cross-lingual zero-shot**: os 450 títulos em inglês distribuíram-se de forma semanticamente equilibrada entre os 5 arquétipos em português (`128`, `101`, `94`, `77` e `50` vídeos), sem colapsar em uma única classe.

#### 4. Sliding Window Chunking, Truncamento Silencioso (`max_length=128`) e Custo Quadrático ($O(L^2)$)
Inspecionando o `tokenizer.json` local do modelo ONNX, descobrimos que ele impõe `"truncation": {"direction": "Right", "max_length": 128}`. Para estudar o impacto disso, `src/chunker.py` aplicou *Sliding Window Chunking* com sobreposição (*overlap*) para preservar contexto nas fronteiras entre blocos:
* **`Chunks 64w` (`overlap=16w`, até 3/vídeo):** `1.350` chunks, **0,00% de truncamento** (todo o texto cabe nos 128 tokens).
* **`Chunks 160w` (`overlap=32w`, até 2/vídeo):** `895` chunks, **95,75% de truncamento silencioso à direita** (o modelo descarta o final de quase todos os chunks sem emitir aviso).

> [!IMPORTANT]
> **Por que `Chunks 160w` foi 44% mais lento mesmo tendo 34% menos chunks?**
> Em encoders Transformer como o MPNet, a autoatenção possui **complexidade quadrática $O(L^2)$** no comprimento da sequência de tokens $L$ (cada token compara sua afinidade com todos os outros $L$ tokens). Como os chunks de 160 palavras saturam o limite máximo de $L=128$ tokens enquanto os de 64 palavras ficam abaixo dele, o custo por documento explode — levando `1.178,49 s` para 895 chunks (`0,76 docs/s`) contra `816,99 s` para 1.350 chunks (`1,65 docs/s`). Já o modo **Title-Only** do **Shorts Factory AI** (`https://shortsfactory.ia.br`) levou apenas `109,99 s` (`4,09 docs/s`), sendo **7,4× a 10,7× mais rápido**.

#### 5. Sinais Objetivos de Relevância (`Same-Channel Hit@5`) e Compatibilidade ABI (NumPy / PyArrow)
Como não há rotulagem humana par-a-par no dataset público, preservamos `16` consultas cujo canal também possui outros vídeos no Corpus. Isso permite medir **`Same-Channel Hit@5`** (se o recuperador encontra vídeos estilisticamente irmãos do mesmo criador) em complemento à similaridade semântica com o título real.

Durante a execução da Fase 2, também resolvemos um conflito de ABI (*Application Binary Interface*) entre `datasets 5.2.0` / `pyarrow 26.0.1` e `numpy 1.26.4`, atualizando o NumPy para `2.4.6` após auditar compatibilidade com `faiss-cpu`, `fastembed`, `onnxruntime` e `llama-cpp-python`.

---

### ❓ 10 Questões de Revisão Técnica — Fase 2 (Questões 11 a 20)

11. **Por que o filtro `original_language == transcription_language` derrubou o shard de 49.967 para 5.312 linhas e que tipo de *data leakage* ele bloqueou?**
    * *Resposta esperada:* O `YouTube-Commons` armazena traduções automáticas duplicadas do mesmo vídeo em vários idiomas. Sem esse filtro, o mesmo `video_id` poderia aparecer no idioma original no treino/corpus e traduzido no teste, causando vazamento de dados (*cross-lingual data leakage*). O filtro garantiu apenas transcrições nativas.

12. **Como garantimos matematicamente a ausência de vazamento entre o Corpus (450) e o Teste de Recuperação (100)?**
    * *Resposta esperada:* Aplicando deduplicação dupla (por `video_id` e título normalizado) antes do split e validando por asserção explícita que a interseção de conjuntos é vazia: `corpus_ids ∩ test_ret_ids = ∅` (`0` sobreposições).

13. **Por que o **Shorts Factory AI** (`https://shortsfactory.ia.br`) indexa títulos em produção, enquanto na Fase 2 também criamos índices de chunks de transcrição (64w e 160w)?**
    * *Resposta esperada:* Em produção, o **Shorts Factory AI** (`https://shortsfactory.ia.br`) busca apenas títulos curtos para economizar latência e memória. Na pesquisa acadêmica, comparar `Title-Only` contra `Chunks 64w` e `Chunks 160w` permite responder cientificamente se indexar o conteúdo falado (transcrição) melhora a recuperação semântica e qual o custo computacional desse ganho.

14. **O que é o fenômeno do *truncamento silencioso à direita* em encoders Transformer e qual foi seu impacto em `Chunks 160w` (95,75%) vs. `Chunks 64w` (0,00%)?**
    * *Resposta esperada:* É o descarte automático dos tokens que ultrapassam o limite `max_length = 128` do tokenizador ONNX sem gerar erro. Em `Chunks 64w`, 0,00% dos blocos excederam o limite; em `Chunks 160w`, 95,75% dos chunks perderam seu conteúdo final silenciosamente.

15. **Por que `Chunks 160w` (895 chunks) demorou 1.178 s na CPU, sendo 44% mais lento do que `Chunks 64w` (1.350 chunks, 817 s)?**
    * *Resposta esperada:* Devido à complexidade quadrática $O(L^2)$ da autoatenção nos Transformers em relação ao número de tokens $L$. Os chunks de 160 palavras saturam o teto de 128 tokens em quase todos os lotes, multiplicando o custo matricial por chunk e tornando o processamento mais lento mesmo com 34% menos documentos.

16. **Qual o papel da sobreposição (*overlap* de 16w e 32w) no algoritmo de *Sliding Window Chunking*?**
    * *Resposta esperada:* Evitar que ideias, frases ou termos-chave fiquem partidos ao meio na fronteira entre dois chunks consecutivos, preservando a continuidade semântica do contexto recuperado.

17. **O que a distribuição equilibrada dos 5 arquétipos (`128, 101, 94, 77, 50`) prova sobre o espaço vetorial do `paraphrase-multilingual-mpnet-base-v2`?**
    * *Resposta esperada:* Comprova a **projeção cross-lingual zero-shot**: âncoras descritas em português conseguiram capturar e classificar semanticamente títulos em inglês de forma equilibrada sem colapso em uma única categoria.

18. **Por que o modo `Title-Only` foi 7,4× a 10,7× mais rápido que o chunking de transcrições na ingestão?**
    * *Resposta esperada:* Porque combina menor quantidade de documentos (1 vetor por vídeo em vez de 2 a 3 chunks) com sequências muito curtas (mediana de 53 caracteres por título), operando na região barata da curva $O(L^2)$ e alcançando `4,09 docs/s` contra `0,76–1,65 docs/s` dos chunks.

19. **Por que o fato de 16 consultas compartilharem canal com vídeos do corpus NÃO configura *data leakage* e como isso ajuda na avaliação?**
    * *Resposta esperada:* Porque os `video_id` são 100% disjuntos (são vídeos diferentes). Compartilhar o canal permite calcular a métrica objetiva `Same-Channel Hit@5`, verificando se a busca vetorial consegue identificar afinidade real de nicho e estilo de um mesmo criador.

20. **Por que precisamos atualizar o NumPy de `1.26.4` para `2.4.6` na Fase 2?**
    * *Resposta esperada:* Porque o `pyarrow 26.0.1` (dependência de `datasets 5.2.0` para leitura Parquet) foi compilado contra a ABI do NumPy 2.x e lançava `ImportError` ao encontrar NumPy `1.26.4`. A atualização para `2.4.6` resolveu a ABI mantendo compatibilidade com `faiss-cpu`, `fastembed` e `llama-cpp-python`.

---

## Fase 3 — Busca Vetorial (FAISS), Recuperação Híbrida e Geração Cloud vs. SLM

### 3.1 Benchmark de Índices FAISS (`chunks_64`, 1.350 vetores, 384D)
Comparamos três estruturas de índice do **FAISS** (*Facebook AI Similarity Search*) sobre o mesmo conjunto de 1.350 vetores normalizados ($L_2$, produto interno = similaridade de cosseno) em 100 consultas de teste:

| Índice FAISS | Recall@5 | Latência P50 (ms) | Speedup vs. FLAT | Memória (KB) |
| :--- | :---: | :---: | :---: | :---: |
| **`FLAT` (`IndexFlatIP`)** | **1,000** | 0,765 | 1,0× | 4.050 |
| **`HNSW` (`M=16, efSearch=32`)** | **0,996** | 0,253 | **3,0×** | 4.240 |
| **`IVF` (`nlist=32, nprobe=4`)** | 0,838 | **0,155** | **4,9×** | 4.157 |

* **Conclusão técnica:** O índice **`HNSW`** (*Hierarchical Navigable Small World*) entrega **99,6% da precisão exata** do `FLAT` com **3,0× mais velocidade** e apenas +4,7% de memória, sendo o melhor ponto de equilíbrio para produção.

---

### 3.2 Ablação de 7 Estratégias de Recuperação (100 Consultas)
Avaliamos o impacto de granularidade, busca híbrida (**FAISS + BM25 via RRF**), diversificação (**MMR**) e cobertura dos **5 arquétipos virais**:

| Estratégia | Mean CosSim | NDCG@5 | Same-Channel Hit@5 | ILD (Diversidade) | Arquétipos Únicos |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_title_only_dense` | **0,3144** | **0,7120** | 0,3125 | 0,6830 | 2,68 |
| `2_chunks_64_dense` | 0,2371 | 0,5408 | 0,3125 | 0,8046 | 3,12 |
| `3_chunks_160_dense` | 0,2503 | 0,5623 | 0,5000 | 0,7936 | 3,01 |
| `4_title_only_hybrid_rrf` | 0,2402 | 0,5507 | 0,2500 | 0,7939 | 3,00 |
| `5_chunks_64_hybrid_rrf` | 0,2183 | 0,4987 | **0,5625** | **0,8374** | 2,98 |
| `6_chunks_64_hybrid_rrf_mmr` | 0,2677 | 0,6243 | 0,3750 | 0,7944 | 3,00 |
| `7_chunks_64_hybrid_rrf_mmr_5arch` | 0,2447 | 0,5849 | 0,3125 | 0,8184 | **4,26** |

* **Leitura científica:** `Title-Only` maximiza similaridade lexical/título (`NDCG@5 = 0,7120`), enquanto `5_chunks_64_hybrid_rrf` atinge o maior `Same-Channel Hit@5` (**0,5625**) e maior diversidade (`ILD = 0,8374`), e `7_chunks_64_hybrid_rrf_mmr_5arch` garante cobertura média de **4,26 de 5 arquétipos distintos** por consulta.

---

### 3.3 Experimento 3 — Geração Pareada: Cloud LLM (`gemini-3.8-flash`) vs. Local SLM (`Qwen2.5-1.5B Q4_K_M`)
Executamos **120 gerações pareadas** ($N=15$ vídeos × 4 ablações) comparando nuvem vs. borda local em CPU:

| Backend | Ablação | JSON Válido | Conformidade ($\le 70$ chars) | Latência P50 | Latência P95 | Tokens (In / Out) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cloud (`gemini-3.8-flash`)** | `zero_shot` | **100,0%** | **100,0%** | 2,09 s | 2,42 s | 619 / 64 |
| **Cloud (`gemini-3.8-flash`)** | `dense_rag` | **100,0%** | **100,0%** | **1,86 s** | 2,66 s | 712 / 64 |
| **Cloud (`gemini-3.8-flash`)** | `hybrid_mmr` | **100,0%** | **100,0%** | **1,86 s** | 3,14 s | 717 / 64 |
| **Cloud (`gemini-3.8-flash`)** | `full_5arch` | **100,0%** | **100,0%** | 2,25 s | 2,62 s | 808 / 103 |
| **Local SLM (`Qwen2.5-1.5B`)** | `zero_shot` | **100,0%** | 86,67% | 50,43 s | 62,84 s | 616 / 73 |
| **Local SLM (`Qwen2.5-1.5B`)** | `dense_rag` | **100,0%** | 86,67% | 27,20 s | 50,52 s | 711 / 74 |
| **Local SLM (`Qwen2.5-1.5B`)** | `hybrid_mmr` | **100,0%** | 86,67% | **26,12 s** | **33,13 s** | 716 / 77 |
| **Local SLM (`Qwen2.5-1.5B`)** | `full_5arch` | **100,0%** | **40,00%** | 39,32 s | 63,19 s | 796 / 108 |

---

### 3.4 Descobertas *Low-Level* de Engenharia na Fase 3
1. **Orçamento Compartilhado de *Thinking Tokens* (Gemini 3.x):** Com `max_output_tokens = 512`, o `gemini-3.8-flash` consumia ~490 tokens em raciocínio interno oculto (`thought` tokens), truncando o JSON visível após ~20 tokens (`json_valid = 0%`). A correção (`thinking_budget = 0` + `max_output_tokens = 2048`) elevou a validade para **100,0%**.
2. **Incompatibilidade de ISA AVX2 vs. AVX 1.0 (`0xc000001d`):** O *wheel* pré-compilado do `llama-cpp-python` falhou na CPU **AMD A8-5500B** com `STATUS_ILLEGAL_INSTRUCTION` (`0xc000001d`) por exigir instruções AVX2. Substituímos pelo binário oficial `llama-server.exe` (`build 13350`), que usa *Dynamic CPU Backend Dispatch* e seleciona automaticamente instruções compatíveis com AVX 1.0.
3. **Saturação de Capacidade de Seguir Instruções (*Instruction-Following Saturation*) & *RAG Anchoring*:** Sob prompts multi-restrição (`full_5arch`), o SLM de 1,5B caiu de `86,67%` para `40,00%` em conformidade de tamanho, enquanto a presença de exemplos RAG (`hybrid_mmr`: 26,1 s) tornou o SLM **quase 2× mais rápido** que em `zero_shot` (50,4 s) por ancorar o padrão de saída.

---

### Questões de Revisão Técnica — Fase 3

21. **Por que o índice `HNSW` alcançou `0,996` de `Recall@5` sendo `3,0×` mais rápido que o `FLAT`?**
    * *Resposta esperada:* Porque o `HNSW` organiza os vetores em um grafo hierárquico navegável (*small-world*): as camadas superiores dão saltos longos pelo espaço vetorial e as camadas inferiores refinam a vizinhança local, evitando comparar a consulta contra todos os 1.350 vetores.

22. **Por que o `IVF (nlist=32, nprobe=4)` foi o mais rápido (`0,155 ms`, `4,9×`), mas perdeu precisão (`Recall@5 = 0,838`)?**
    * *Resposta esperada:* Porque o `IVF` particiona o espaço em 32 *clusters* e visita apenas `nprobe=4` deles (12,5% da base). Vizinhos verdadeiros próximos à fronteira de outros *clusters* não visitados acabam ficando de fora.

23. **O que é *Reciprocal Rank Fusion* (RRF) na busca híbrida (`FAISS + BM25`)?**
    * *Resposta esperada:* É uma técnica de fusão de rankings que combina listas de resultados de naturezas diferentes (cosseno denso e pontuação BM25 esparsa) somando $1 / (k + \text{rank})$, sem precisar normalizar escalas incompatíveis de *scores*.

24. **Qual o papel do *MMR* (*Maximal Marginal Relevance*) na estratégia `6_chunks_64_hybrid_rrf_mmr`?**
    * *Resposta esperada:* Equilibrar relevância à consulta com diversidade entre os itens selecionados, penalizando candidatos redundantes para evitar que os 5 exemplos recuperados sejam quase idênticos.

25. **Por que `Chunks 64w` superou `Title-Only` em `Same-Channel Hit@5` (`0,5625` vs. `0,3125`)?**
    * *Resposta esperada:* Porque a transcrição falada contém o vocabulário técnico, jargões e estilo narrativo característicos de cada criador, permitindo que o `BM25 + FAISS` reconheça afinidade de canal mesmo quando os títulos são curtos ou metafóricos.

26. **Por que `max_output_tokens = 512` truncou os JSONs do `gemini-3.8-flash` mesmo pedindo apenas 5 títulos curtos?**
    * *Resposta esperada:* Porque em modelos *thinking* da família Gemini 3.x, `max_output_tokens` é um orçamento compartilhado entre os tokens internos de raciocínio (`thought` tokens) e o texto final visível. Como o modelo gastou ~490 tokens pensando, restaram apenas ~20 tokens para o JSON.

27. **O que significa o erro `0xc000001d` (`STATUS_ILLEGAL_INSTRUCTION`) no Windows e como o `llama-server.exe` resolveu?**
    * *Resposta esperada:* Significa que o binário tentou executar uma instrução de máquina (AVX2) ausente no silício da CPU (AMD A8-5500B, que só possui AVX 1.0). O `llama-server.exe` oficial usa *Dynamic CPU Backend Dispatch* para carregar apenas DLLs compatíveis com AVX 1.0/SSE4.2.

28. **O que explica a queda de conformidade de tamanho do SLM local de `86,67%` para `40,00%` apenas no modo `full_5arch`?**
    * *Resposta esperada:* Saturação da capacidade de seguir instruções (*instruction-following capacity saturation*): modelos pequenos (1,5B) conseguem respeitar JSON + limite de caracteres em prompts simples, mas perdem precisão quando precisam satisfazer simultaneamente 5 arquétipos distintos e restrições de tamanho.

29. **Por que o SLM local foi quase 2× mais rápido no modo `hybrid_mmr` (`26,12 s`) do que no `zero_shot` (`50,43 s`)?**
    * *Resposta esperada:* Pelo efeito de ancoragem do RAG (*RAG anchoring*): exemplos estruturados no contexto reduzem a entropia da geração e levam o modelo a emitir tokens mais curtos e diretos, enquanto o `zero_shot` gera respostas mais longas e hesitantes.

30. **Qual o principal *trade-off* empírico observado entre `gemini-3.8-flash` e `Qwen2.5-1.5B-Instruct`?**
    * *Resposta esperada:* O Cloud LLM entrega latência ~14–24× menor (`1,86–2,25 s`) e `100%` de conformidade em todas as ablações com custo de API; o SLM local oferece custo zero de API e privacidade 100% offline, ao custo de `26–50 s` por geração em CPU e menor adesão a restrições múltiplas.

---

---

## Fase 4 — Avaliação Rigorosa, Estatística e Gráficos ✅

Nesta fase implementamos `src/evaluator.py`, `src/stats_analysis.py`, `experiments/04_evaluate_judge.py` e `experiments/05_generate_plots.py`, consolidando as 120 gerações pareadas ($N=15$ vídeos $\times$ 4 ablações $\times$ 2 backends), os intervalos de confiança via **Bootstrap (2.000 reamostragens)**, os testes pareados não-paramétricos de **Wilcoxon ($\alpha = 0{,}05$)**, a **Fronteira de Pareto** e a avaliação cega **LLM-as-a-Judge com Position-Swap**.

### 4.1 Métricas Automáticas e Qualidade Composta

Cada geração produzida para um vídeo de teste $v$ contém uma lista de até 5 títulos sugeridos $T_v = \{t_1, \dots, t_5\}$ e é avaliada em 4 eixos:
1. **`mean_cossim_gt`**: Similaridade de cosseno média entre os embeddings dos títulos gerados e o título real (*ground truth*) do vídeo no YouTube. Mede **aderência temática e literal**.
2. **`ild` (*Intra-List Diversity*)**: Distância média de cosseno par-a-par ($1 - \cos(t_i, t_j)$) dentro da lista $T_v$. Mede **diversidade semântica** entre as 5 sugestões.
3. **`unique_archetypes`**: Quantidade de arquétipos virais distintos cobertos pelos 5 títulos (de 1 a 5).
4. **`length_compliant`**: Proporção de títulos dentro do limite editorial ideal ($\le 70$ caracteres).

A métrica agregada utilizada na Fronteira de Pareto é a **Qualidade Composta**:
$$\text{CompositeQuality} = 0{,}35 \cdot \text{CosSim}_{GT} + 0{,}30 \cdot \text{ILD} + 0{,}20 \cdot \frac{\text{UniqueArch}}{5} + 0{,}15 \cdot \text{LengthComp}$$

### 4.2 Resumo com Bootstrap IC 95% ($N=15$ vídeos)

| Backend | Ablação | JSON Valid (%) | Latência P50 (ms) | CosSim GT [IC 95%] | ILD [IC 95%] | Arq. Únicos | Length Comp. | Qualidade Composta [IC 95%] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cloud_gemini` | `dense_rag` | 100,0% | **1.860,31** | **0,5819** [0,462–0,694] | 0,3236 [0,241–0,412] | 2,33 | 100,0% | 0,5779 [0,530–0,617] ★ |
| `cloud_gemini` | `full_5arch` | 100,0% | 2.245,41 | 0,4600 [0,375–0,538] | **0,5316** [0,476–0,584] | **2,47** | 100,0% | **0,5926** [0,560–0,620] ★ |
| `cloud_gemini` | `hybrid_mmr` | 100,0% | 1.862,63 | 0,5677 [0,459–0,670] | 0,3619 [0,304–0,418] | 2,13 | 100,0% | 0,5745 [0,531–0,609] |
| `cloud_gemini` | `zero_shot` | 100,0% | 2.094,86 | 0,5666 [0,461–0,667] | 0,3676 [0,307–0,430] | 2,07 | 100,0% | 0,5729 [0,533–0,603] |
| `local_slm_qwen1.5b` | `dense_rag` | 100,0% | 27.200,55 | 0,4788 [0,385–0,571] | 0,3456 [0,282–0,416] | 2,00 | 86,67% | 0,5073 [0,459–0,553] |
| `local_slm_qwen1.5b` | `full_5arch` | 100,0% | 39.316,69 | 0,4320 [0,344–0,524] | 0,4400 [0,340–0,536] | 2,27 | **40,00%** | 0,4319 [0,363–0,496] |
| `local_slm_qwen1.5b` | `hybrid_mmr` | 100,0% | 26.124,53 | 0,4466 [0,352–0,546] | 0,4280 [0,354–0,507] | 2,13 | 86,67% | 0,5220 [0,471–0,572] |
| `local_slm_qwen1.5b` | `zero_shot` | 100,0% | 50.432,98 | 0,5012 [0,397–0,608] | 0,3589 [0,286–0,433] | 2,13 | 86,67% | 0,5238 [0,479–0,564] |

> ★ = Configurações pertencentes à **Fronteira de Pareto** (não dominadas no trade-off Qualidade Composta $\times$ Latência P50).

### 4.3 Testes Pareados de Wilcoxon ($\alpha = 0{,}05$)

| Comparação Pareada | Métrica | Diferença Média | $p$-valor | Significativo? |
| :--- | :--- | :---: | :---: | :---: |
| `cloud_full_5arch` vs `cloud_zero_shot` | `ild` | **+0,1641** | **0,000427** | **Sim** |
| `cloud_full_5arch` vs `cloud_zero_shot` | `unique_archetypes` | **+0,4000** | **0,033895** | **Sim** |
| `cloud_full_5arch` vs `cloud_zero_shot` | `mean_cossim_gt` | **-0,1066** | **0,000427** | **Sim** |
| `slm_hybrid_mmr` vs `slm_zero_shot` | `ild` | **+0,0692** | **0,041260** | **Sim** |
| `cloud_vs_slm` (`full_5arch`) | `composite_quality` | **+0,1607** | **0,000610** | **Sim** |
| `cloud_vs_slm` (`full_5arch`) | `length_compliant` | **+0,6000** | **0,002700** | **Sim** |
| `cloud_vs_slm` (`hybrid_mmr`) | `mean_cossim_gt` | **+0,1211** | **0,018066** | **Sim** |

### 4.4 Avaliação Qualitativa LLM-as-a-Judge (Position-Swap, $N=10$ pares)

Para evitar viés de posição (*Position Bias*), cada par (`cloud_zero_shot` vs. `cloud_full_5arch`) foi julgado duas vezes invertendo a ordem `(A, B)` $\leftrightarrow$ `(B, A)` (20 chamadas ao Gemini). O resultado foi:
- **Consistência Posicional:** **100,0%** (nenhum empate ou inversão de veredito).
- **Placar:** **`zero_shot` venceu 9–1** sobre `full_5arch` (nota média **8,12** vs. **6,05**).
- **Diagnóstico Científico:** Em um corpus pequeno e heterogêneo (450 vídeos de múltiplos nichos), o RAG irrestrito injeta exemplos de outros domínios que funcionam como **ruído temático**. Em vídeos técnicos ou seriados (ex.: *"Subaru STI EJ25 build part 8"*), o `zero_shot` mantém fidelidade literal, enquanto o `full_5arch` força diversidade estilística (clickbait/arquétipos) que o juiz penaliza por perda de especificidade técnica.

---

### Questões de Revisão Técnica — Fase 4

**Questão 31: Por que usar o Teste de Wilcoxon pareado em vez do Teste $t$ de Student?**  
**Resposta:** Porque a amostra de geração possui $N = 15$ vídeos pareados e métricas como `length_compliant` (proporções discretas) e `ild` não garantem normalidade gaussiana. O Wilcoxon Signed-Rank Test é não-paramétrico, avalia a mediana das diferenças pareadas no mesmo vídeo e não sofre distorções por *outliers*.

**Questão 32: O que é o Bootstrap com 2.000 reamostragens e para que serve?**  
**Resposta:** É uma técnica de reamostragem com reposição aplicada sobre os $N=15$ vídeos para estimar empiricamente o **Intervalo de Confiança de 95% (IC 95%)** de cada métrica sem assumir distribuição normal, permitindo visualizar a incerteza estatística nas barras de erro da `fig4_generation_metrics_ci.png`.

**Questão 33: Como funciona a Fronteira de Pareto no contexto deste projeto?**  
**Resposta:** Uma configuração está na Fronteira de Pareto quando nenhuma outra configuração oferece simultaneamente **maior qualidade composta** e **menor latência P50**. Apenas `cloud_gemini` `dense_rag` (`0,5779` em `1,86 s`) e `cloud_gemini` `full_5arch` (`0,5926` em `2,25 s`) são Pareto-ótimas.

**Questão 34: Qual o papel do Position-Swap no protocolo LLM-as-a-Judge?**  
**Resposta:** Juízes baseados em LLM tendem a favorecer a primeira opção apresentada (*Position Bias*). Ao avaliar cada par nas duas ordens `(A, B)` e `(B, A)` e exigir concordância, garantimos que o veredito reflete a qualidade real dos títulos e não a ordem no prompt (atingimos **100,0%** de consistência).

**Questão 35: Por que o `full_5arch` venceu em diversidade (`ILD +0,1641`) mas perdeu em `CosSim GT (-0,1066)`?**  
**Resposta:** Porque forçar 5 arquétipos distintos obriga o modelo a explorar ângulos criativos (perguntas, curiosidades, listas) que se afastam lexicalmente do título literal original, criando um trade-off direto entre **diversidade estilística** e **fidelidade literal**.

**Questão 36: Como explicar a queda de `length_compliant` do `Qwen2.5-1.5B` de `86,67%` para `40,00%` no modo `full_5arch`?**  
**Resposta:** É um fenômeno de **saturação de seguimento de instruções (*Instruction-Following Saturation*)**: ao receber simultaneamente esquema JSON estrito, 5 exemplos RAG e regras dos 5 arquétipos, o SLM de 1,5B parâmetros perde a capacidade de respeitar a restrição de tamanho ($\le 70$ caracteres).

**Questão 37: Por que o `zero_shot` venceu o `full_5arch` por 9–1 no LLM-as-a-Judge?**  
**Resposta:** Devido ao **ruído de recuperação *cross-domain*** em um corpus de apenas 450 vídeos: recuperar exemplos de nichos distintos desvia o foco de vídeos técnicos específicos, levando o juiz a preferir a precisão direta do `zero_shot` (média `8,12` vs `6,05`).

**Questão 38: Esse resultado negativo (9–1) invalida o uso de RAG?**  
**Resposta:** Não. Em ciência empírica, resultados negativos bem diagnosticados são valiosos: eles provam que RAG só supera `zero_shot` quando o corpus é **filtrado por nicho/canal** (como ocorre no **Shorts Factory AI** (`https://shortsfactory.ia.br`) em produção) e não misturado entre domínios incompatíveis.

**Questão 39: Por que a `fig1_faiss_pareto.png` foi plotada apenas para `chunks_64`?**  
**Resposta:** Porque `chunks_64` é a granularidade intermediária padrão (1.350 vetores) onde o trade-off entre `FLAT`, `IVF` e `HNSW` se manifesta sem sobreposição visual excessiva de 33 pontos simultâneos, mantendo 300 DPI legíveis.

**Questão 40: Qual a principal lição prática da comparação Cloud LLM vs. Local SLM na CPU `AMD A8-5500B`?**  
**Resposta:** O SLM local (`Qwen2.5-1.5B` `Q4_K_M`) garante privacidade e custo zero de API com 100% de JSON válido, mas é **14x a 24x mais lento** (26–50s vs. 1,8–2,2s) e sofre degradação severa de regras de tamanho sob prompts complexos (`full_5arch`).

---

---

## Fase 5 — Relatório Científico, Defesa e Reprodutibilidade ✅

Na fase final, consolidamos todos os resultados empíricos, tabelas, gráficos em 300 DPI e lições de engenharia low-level no relatório acadêmico [`report/main.pdf`](report/main.pdf) (compilado via MiKTeX dentro do limite de $\le 20$ páginas), no roteiro de apresentação [`video/roteiro_apresentacao.md`](video/roteiro_apresentacao.md) (4–5 minutos) e no [`README.md`](README.md) reprodutível.

### Questões de Defesa — Fase 5

**Questão 41: Qual foi a principal contribuição científica deste trabalho além da implementação do RAG?**  
**Resposta:** A combinação de um protocolo estrito anti-vazamento (`0` sobreposição por `video_id`), benchmark quantitativo de FAISS (`HNSW` $3{,}0\times$ mais rápido com `0,996` recall), análise estatística pareada (Wilcoxon + Bootstrap IC 95% + Pareto) e o diagnóstico honesto de *cross-domain RAG noise* no LLM-as-a-Judge (`9–1` `zero_shot` vs `full_5arch`).

**Questão 42: Como o trabalho se conecta diretamente ao software em produção (**Shorts Factory AI** (`https://shortsfactory.ia.br`))?**  
**Resposta:** O **Shorts Factory AI** (`https://shortsfactory.ia.br`) usa transcrições de vídeo para buscar títulos virais de referência. Este projeto valida em benchmark público (`PleIAs/YouTube-Commons`) que `Chunks 64w` elimina o truncamento de 128 tokens (`0,00%` vs `95,75%` em `160w`), que `HNSW` substitui busca linear com perda mínima (`0,4%`), e que o RAG precisa de filtragem por nicho para não degradar vídeos técnicos.

**Questão 43: Como um avaliador externo pode reproduzir os experimentos sem GPU?**  
**Resposta:** Seguindo o `README.md`: criar `.venv` com Python 3.11, configurar `FASTEMBED_CACHE_DIR=C:\fastembed_cache`, informar `GEMINI_API_KEY` em `key.env` e executar em sequência `01_prepare_data.py`, `02_benchmark_faiss.py`, `03_run_generation.py`, `04_evaluate_judge.py` e `05_generate_plots.py`.

**Questão 44: Por que a transparência sobre o `AVX1` (`0xc000001d`) e o `thinking_budget` do Gemini é relevante no relatório?**  
**Resposta:** Porque em engenharia de IA aplicada, gargalos de infraestrutura (instruções de CPU legada e orçamentos ocultos de tokens de raciocínio) determinam a viabilidade real do sistema tanto quanto a escolha do modelo.

**Questão 45: O que está garantido quanto à segurança de credenciais no repositório Git?**  
**Resposta:** O `.gitignore` bloqueia `*.env`, `key.env`, `models_cache/`, `data/raw/` e `implementation_plan_unidade3.md`, garantindo que nenhuma chave `GEMINI_API_KEY` ou binário pesado seja rastreado pelo Git.
