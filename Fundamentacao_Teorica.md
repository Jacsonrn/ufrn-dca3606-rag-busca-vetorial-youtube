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
* **Isolamento vs. Produção (`seletortiktok`):** Manter os experimentos em repositório acadêmico isolado (`ufrn-dca3606-rag-busca-vetorial-youtube`) evita contaminar o software em produção, garante reprodutibilidade com `seed=42`, dependências travadas em `.venv` e proteção de credenciais (`.env` no `.gitignore`).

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

9. **Por que criamos um repositório acadêmico isolado em vez de rodar os experimentos diretamente no app `seletortiktok` em produção?**
   * *Resposta esperada:* Para evitar acoplamento com APIs externas pagas, não impactar usuários ou dados de produção, garantir reprodutibilidade científica com sementes fixas (`seed=42`) e permitir ablações controladas (como comparar chunking de transcrições vs. títulos) que não existem no pipeline de produção.

10. **Qual o papel conjunto de `.venv`, `seed=42` e `.env` no `.gitignore` para reprodutibilidade e segurança?**
    * *Resposta esperada:* O `.venv` isola versões exatas de bibliotecas evitando conflitos de dependência; `seed=42` garante que splits e inicializações aleatórias produzam exatamente os mesmos resultados em qualquer máquina; e `.env` no `.gitignore` assegura que chaves privadas (como `GEMINI_API_KEY`) nunca sejam vazadas no repositório público do GitHub.

---

# 📅 FASE 2: Engenharia do Dataset, Anti-Leakage, Embeddings e Chunking

Nesta fase, executamos o pipeline completo de preparação de dados (`experiments/01_prepare_data.py`), aplicando filtragem rigorosa anti-vazamento (*data leakage*) sobre o dataset público `PleIAs/YouTube-Commons` (`cctube_0.parquet`), classificando o corpus nos 5 arquétipos de copywriting do `seletortiktok` e comparando empiricamente três estratégias de representação vetorial em CPU: **Title-Only**, **Chunks 64w** e **Chunks 160w**.

---

### 📊 Tabela Empírica Consolidada (Fase 2 — `data/results/phase2_preparation_metrics.json`)

| Estratégia de Representação | Documentos | Tempo CPU (`A8-5500B`) | Vazão (`docs/s`) | Truncamento >128 tok |
| :--- | ---: | ---: | ---: | ---: |
| **Title-Only** (padrão `seletortiktok`) | 450 títulos | **109,99 s** | **4,09** | **0,00%** |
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

#### 2. Ponte Produção (`seletortiktok`) vs. Benchmark Científico (`YouTube-Commons`)
No software em produção (`seletortiktok`), os títulos de referência são filtrados por métricas de engajamento da YouTube Data API (`outlier_score >= 2.0` e `VPD >= p75`). O `YouTube-Commons` (licença CC-BY-4.0) não fornece `view_count`, mas oferece **transcrições reais completas + títulos reais** sem restrições de propriedade intelectual.

Para unir os dois mundos, aplicamos as mesmas **5 âncoras de copywriting (`ANCHORS`)** do `seletortiktok` sobre os embeddings dos `450` títulos do corpus, rotulando cada vídeo no arquétipo mais próximo por similaridade de cosseno.

#### 3. Projeção Cross-Lingual Zero-Shot no Espaço de 768 Dimensões
Embora os `450` títulos filtrados estejam em inglês (`en`) e as 5 âncoras (`ANCHORS`) estejam escritas em português (`pt`), o encoder `paraphrase-multilingual-mpnet-base-v2` foi treinado via destilação de conhecimento multilíngue para alinhar significados equivalentes entre idiomas na mesma região geométrica de $\mathbb{R}^{768}$.

O resultado empírico confirmou essa **projeção cross-lingual zero-shot**: os 450 títulos em inglês distribuíram-se de forma semanticamente equilibrada entre os 5 arquétipos em português (`128`, `101`, `94`, `77` e `50` vídeos), sem colapsar em uma única classe.

#### 4. Sliding Window Chunking, Truncamento Silencioso (`max_length=128`) e Custo Quadrático ($O(L^2)$)
Inspecionando o `tokenizer.json` local do modelo ONNX, descobrimos que ele impõe `"truncation": {"direction": "Right", "max_length": 128}`. Para estudar o impacto disso, `src/chunker.py` aplicou *Sliding Window Chunking* com sobreposição (*overlap*) para preservar contexto nas fronteiras entre blocos:
* **`Chunks 64w` (`overlap=16w`, até 3/vídeo):** `1.350` chunks, **0,00% de truncamento** (todo o texto cabe nos 128 tokens).
* **`Chunks 160w` (`overlap=32w`, até 2/vídeo):** `895` chunks, **95,75% de truncamento silencioso à direita** (o modelo descarta o final de quase todos os chunks sem emitir aviso).

> [!IMPORTANT]
> **Por que `Chunks 160w` foi 44% mais lento mesmo tendo 34% menos chunks?**
> Em encoders Transformer como o MPNet, a autoatenção possui **complexidade quadrática $O(L^2)$** no comprimento da sequência de tokens $L$ (cada token compara sua afinidade com todos os outros $L$ tokens). Como os chunks de 160 palavras saturam o limite máximo de $L=128$ tokens enquanto os de 64 palavras ficam abaixo dele, o custo por documento explode — levando `1.178,49 s` para 895 chunks (`0,76 docs/s`) contra `816,99 s` para 1.350 chunks (`1,65 docs/s`). Já o modo **Title-Only** do `seletortiktok` levou apenas `109,99 s` (`4,09 docs/s`), sendo **7,4× a 10,7× mais rápido**.

#### 5. Sinais Objetivos de Relevância (`Same-Channel Hit@5`) e Compatibilidade ABI (NumPy / PyArrow)
Como não há rotulagem humana par-a-par no dataset público, preservamos `16` consultas cujo canal também possui outros vídeos no Corpus. Isso permite medir **`Same-Channel Hit@5`** (se o recuperador encontra vídeos estilisticamente irmãos do mesmo criador) em complemento à similaridade semântica com o título real.

Durante a execução da Fase 2, também resolvemos um conflito de ABI (*Application Binary Interface*) entre `datasets 5.2.0` / `pyarrow 26.0.1` e `numpy 1.26.4`, atualizando o NumPy para `2.4.6` após auditar compatibilidade com `faiss-cpu`, `fastembed`, `onnxruntime` e `llama-cpp-python`.

---

### ❓ 10 Questões de Revisão Técnica — Fase 2 (Questões 11 a 20)

11. **Por que o filtro `original_language == transcription_language` derrubou o shard de 49.967 para 5.312 linhas e que tipo de *data leakage* ele bloqueou?**
    * *Resposta esperada:* O `YouTube-Commons` armazena traduções automáticas duplicadas do mesmo vídeo em vários idiomas. Sem esse filtro, o mesmo `video_id` poderia aparecer no idioma original no treino/corpus e traduzido no teste, causando vazamento de dados (*cross-lingual data leakage*). O filtro garantiu apenas transcrições nativas.

12. **Como garantimos matematicamente a ausência de vazamento entre o Corpus (450) e o Teste de Recuperação (100)?**
    * *Resposta esperada:* Aplicando deduplicação dupla (por `video_id` e título normalizado) antes do split e validando por asserção explícita que a interseção de conjuntos é vazia: `corpus_ids ∩ test_ret_ids = ∅` (`0` sobreposições).

13. **Por que o `seletortiktok` indexa títulos em produção, enquanto na Fase 2 também criamos índices de chunks de transcrição (64w e 160w)?**
    * *Resposta esperada:* Em produção, o `seletortiktok` busca apenas títulos curtos para economizar latência e memória. Na pesquisa acadêmica, comparar `Title-Only` contra `Chunks 64w` e `Chunks 160w` permite responder cientificamente se indexar o conteúdo falado (transcrição) melhora a recuperação semântica e qual o custo computacional desse ganho.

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

> 📌 **Documento Incremental:** As seções da **Fase 3** (Benchmark FAISS + Geração Híbrida), **Fase 4** (Avaliação LLM-as-a-Judge + Testes Estatísticos) e **Fase 5** (Relatório LaTeX/PDF + Roteiro de Vídeo) serão adicionadas automaticamente ao término de cada fase.
