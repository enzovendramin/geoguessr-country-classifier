# GeoGuessr AI — Planos e decisões

> **Status:** Etapas 0–5 concluídas. Modelo principal: **StreetCLIP congelado + classificador linear** (90,7% na validação)  
> **Última atualização:** 2026-11-14  
> **Próxima etapa:** decisões pendentes (confirmar o StreetCLIP como modelo principal; teste com fotos novas do Mapillary?); depois Etapa 6, curva de aprendizado ou P2.  
> Este documento registra **planos, regras e decisões**. Medições, resultados e comentários ficam em [GeoGuessr_AI_RESULTS.md](GeoGuessr_AI_RESULTS.md).

## 1. Visão geral

Desenvolver um modelo de *computer vision* capaz de **identificar o país de uma imagem estática de rua** e disponibilizá-lo em um jogo próprio, inspirado no GeoGuessr, para comparar palpites humanos e do modelo.

O objetivo da V1 é construir um projeto **reprodutível e incremental**, que funcione com um subconjunto pequeno de imagens e permita aumentar o volume de dados depois sem redesenhar o pipeline.

### Dentro do escopo da V1

- Classificação entre um conjunto fechado de **16 países**.
- Treino e avaliação com imagens do **OpenStreetView-5M (OSV-5M)**.
- Jogo simples com imagens estáticas do conjunto de teste.
- Comparação controlada entre distribuição de treino proporcional à original e distribuição balanceada.
- Expansão progressiva do número de imagens por país.

### Fora do escopo da V1

- Prever latitude e longitude.
- Navegar/caminhar entre imagens; panoramas 360°.
- Reconhecer explicitamente idioma, placas, postes ou outras pistas.
- Agente autônomo e integração com partidas online do GeoGuessr.
- Treinar grandes modelos do zero.
- Heatmaps explicativos e detecção explícita de pistas (planejados para versões posteriores, não obrigatórios na V0).

## 2. Decisões tomadas

| Área | Decisão | Situação |
|---|---|---|
| Dataset | OSV-5M | Definido para V1 |
| Qualidade das imagens | Usar o OSV-5M **sem filtro de qualidade** (muitas fotos de dashcam, com capô, reflexos ou textos sobrepostos; ver resultados §1.5). Filtro automático com CLIP foi considerado e não adotado | Definido em 2026-11-14 |
| Tarefa | Classificação multiclasse de país por imagem | Definido |
| Número de países | 16 na V1, escolhidos entre os elegíveis | Definido |
| Lista dos 16 países | US, CA, MX, BR, AR, GB, FR, ES, PT, RU, TR, JP, TH, AU, NZ, ZA (`configs/countries.yaml`; ver 3.1) | Definido em 2026-11-13 |
| Elegibilidade de país | ≥10.000 imagens no split oficial de treino **e** ≥500 no split oficial de teste | Definido; 38 elegíveis (resultados §1.1) |
| Limite máximo de treino | 10.000 imagens por país | Definido como teto, não obrigação de baixar tudo |
| Seleção dentro de cada país | Sorteio simples com semente fixa (distribuição natural das fotos, sem reponderação geográfica) | Definido em 2026-11-13; reponderação pode ser revista depois |
| Validação | 500 imagens/país do treino oficial; remove-se do treino tudo a <1 km de uma imagem de validação e toda sequência compartilhada (mesmas regras do OSV-5M entre treino e teste) | Definido em 2026-11-13 |
| Sequências | O treino do OSV-5M tem várias fotos por sequência; não há limite por sequência dentro do treino, mas sequências não são compartilhadas entre treino e validação | Corrigido em 2026-11-13 (resultados §1.3) |
| Experimento A | Proporcional à frequência original no treino, com piso de 200/país (hoje não acionado: mínimo = 231, AR) | Definido em 2026-11-13 |
| Treino/teste | Preservar os splits oficiais e não usar imagens do teste para treinar | Definido |
| Jogo | Imagens estáticas do teste; distribuição uniforme por país | Definido |
| Hardware | Local: RTX 3050 Laptop 6 GB (CUDA ok), 16 GB RAM, ~21 GB livres em disco. DCE solicitado via professor, ainda sujeito à autorização | Em andamento |
| Download das imagens | Leitura parcial remota dos zips do Hugging Face (*range requests*), uma requisição por imagem. Ver 3.5 | Em uso desde 2026-11-13 |
| Armazenamento local | Guardar imagens + manifestos (+ código no git). CSVs brutos e índice podem ser apagados depois de gerar e verificar **todos** os manifestos | Definido |
| Pré-processamento | Reduzir a 256 px de altura e recortar 224×224 (aleatório no treino, central na avaliação), eliminando o atalho da proporção 4:3/16:9. **Nunca espelhar horizontalmente** (inverteria o sentido do trânsito e o texto) | Definido em 2026-11-13 |
| Seleção da época | Guardar os pesos da época com melhor accuracy de validação | Definido em 2026-11-13 |
| Métrica top-3 | Incluir top-3 accuracy nas métricas | Definido |
| Foco do desenvolvimento | Construir e aprimorar um modelo principal, não fazer benchmark exaustivo de arquiteturas. O baseline do zero não será otimizado | Definido |
| Jogo web — arquitetura | Previsões e heatmaps **pré-calculados** por `scripts/export_game_predictions.py`; servidor **FastAPI** só entrega dados; página em **HTML/CSS/JavaScript puro** (sem framework); mapa com **Leaflet** + OpenStreetMap. Código em `webapp/` | Definido em 2026-11-14 |
| Jogo web — regras | Partidas de **10 rodadas**; país sorteado uniformemente e depois uma imagem dele; botões com o **nome do país** (bandeiras talvez depois); após o palpite: resposta, top-3 da IA, heatmap e **mapa com o local real** | Definido em 2026-11-14 |
| Jogo web — apresentação | Página em **inglês**, fundo claro, ranking **top-10** da IA. O jogador vê a **foto inteira**, enquanto a IA vê só o quadrado central (49–66% da largura). A comparação humano × IA não é de informação igual; levar isso em conta ao interpretar placares | Definido em 2026-11-14 |
| Jogo web — imagens | **Validação** durante o desenvolvimento; **teste** só no fim do projeto (`GAME_SPLIT=test`), para não "espiar" o teste | Definido em 2026-11-14 |
| Etapa 5 — critério de escolha | Fixado **antes** dos resultados: maior **accuracy na validação**; se a diferença for < 1 ponto percentual (margem de erro de ±1,1 p.p.), escolher o modelo **mais leve** | Definido em 2026-11-14 |
| Etapa 5 — protocolo | Treino em **P1** (mesmo do baseline); encoder congelado, embeddings extraídos uma vez, sem augmentation; pré-processamento padrão de cada modelo com recorte quadrado central (EfficientNet 224 px, StreetCLIP 336 px); regularização do classificador linear escolhida na validação; zero-shot com os nomes dos países como rótulos | Definido em 2026-11-14 |
| **Modelo principal** | **StreetCLIP congelado + classificador linear** (C = 0,01), escolhido pelo critério fixado: 90,7% contra 45,8% da EfficientNet-B0 (resultados §2.2) | Definido em 2026-11-14 |
| Heatmap do StreetCLIP | **Grad-CAM adaptado a ViT**: tokens dos 24×24 pedaços na entrada do último bloco; tokens "fora da escala" (norma > 3× a mediana) zerados; suavização gaussiana de ~1 pedaço. Implementado em `ViTGradCAM` (`src/geoguessr_ai/gradcam.py`) | Definido em 2026-11-14 |
| StreetCLIP — ressalvas aceitas | Licença **CC BY-NC 4.0** (uso não comercial: ok para o curso e um site gratuito). Dados de pré-treino **não divulgados** (1,1 M fotos de rua, 101 países): possível sobreposição com o Mapillary/OSV-5M, impossível de verificar; registrar como ressalva nos resultados | Aceito em 2026-11-14 |
| Documentação | Dois documentos: este (planos e decisões) e `GeoGuessr_AI_RESULTS.md` (resultados e comentários). Análise conjunta no fim do projeto | Definido em 2026-11-14 |
| Explicabilidade | Investigar heatmaps de regiões relevantes na imagem | Extensão futura |
| Pistas de jogadores | Investigar linguagem, direção do tráfego e posição do Sol, aprendidas implicitamente ou fornecidas explicitamente | Extensão futura |

## 3. Plano de dados

### 3.1 Seleção dos países

1. Ler metadados oficiais do OSV-5M.
2. Manter países com **pelo menos 10.000 imagens de treino e 500 de teste**.
3. Escolher **16 países** entre os elegíveis, considerando diversidade geográfica e alguma semelhança visual entre classes.
4. Fixar a lista em um arquivo de configuração e não mudá-la durante a comparação principal.

**Lista definida (2026-11-13):**

| País | Região | Mão | Papel na seleção | Treino | Teste |
|---|---|---|---|---:|---:|
| US — EUA | América do Norte | direita | Referência; par difícil com CA | 1.218.664 | 23.875 |
| CA — Canadá | América do Norte | direita | Par difícil com US | 84.299 | 9.580 |
| MX — México | América Latina | direita | Espanhol nas Américas | 53.468 | 4.759 |
| BR — Brasil | América do Sul | direita | Português nas Américas; par de idioma com PT | 140.599 | 10.425 |
| AR — Argentina | América do Sul | direita | Vizinho do BR com outro idioma | 41.581 | 4.260 |
| GB — Reino Unido | Europa | esquerda | Mão inglesa na Europa | 137.648 | 1.491 |
| FR — França | Europa | direita | Europa ocidental, muito bem coberta | 242.074 | 2.047 |
| ES — Espanha | Europa | direita | Par difícil com PT | 96.508 | 2.470 |
| PT — Portugal | Europa | direita | Par difícil com ES | 51.551 | 689 |
| RU — Rússia | Europa/Ásia | direita | Escrita cirílica; paisagens variadas | 222.351 | 14.984 |
| TR — Turquia | Europa/Ásia | direita | Único representante do Oriente Médio | 43.877 | 3.537 |
| JP — Japão | Ásia | esquerda | Escrita japonesa | 209.205 | 2.128 |
| TH — Tailândia | Sudeste Asiático | esquerda | Escrita tailandesa | 74.763 | 2.682 |
| AU — Austrália | Oceania | esquerda | Par difícil com NZ | 162.138 | 11.052 |
| NZ — Nova Zelândia | Oceania | esquerda | Par difícil com AU | 45.530 | 2.653 |
| ZA — África do Sul | África | esquerda | Único representante africano | 53.443 | 2.969 |

Critérios usados: todos os continentes; pares visualmente difíceis (US×CA, ES×PT, AU×NZ); escritas diferentes (latina, cirílica, japonesa, tailandesa); 6 países de mão inglesa para o estudo do sentido do trânsito. Todos têm ≥41 mil imagens de treino (folga para P4 + validação) e concentração baixa (≤8% das imagens na célula mais cheia).

Países elegíveis descartados por limitação dos dados: OM, EC, VN, TN (perto do mínimo de 10.000, sem folga para P4 + validação); PE, CL, MA, OM, EC (>14% das imagens numa só célula). A Polônia foi trocada pela Nova Zelândia para reduzir o peso da Europa e criar o par AU×NZ. Aumentar o número de países fica como possível V2.

### 3.2 Subconjuntos aninhados de treinamento

Os conjuntos maiores devem **conter** integralmente os menores, com seleção e semente fixas.

| Fase | Imagens/país | Total em 16 países | Finalidade |
|---|---:|---:|---|
| P0 | 200 | 3.200 | Smoke test do pipeline |
| P1 | 1.000 | 16.000 | Primeira comparação de balanceamento |
| P2 | 2.000 | 32.000 | Experimento principal inicial |
| P3 (opcional) | 5.000 | 80.000 | Curva de aprendizado |
| P4 (opcional) | 10.000 | 160.000 | Limite de expansão planejado |

**Não** baixar antecipadamente 160 mil imagens: primeiro gerar manifestos com IDs e metadados, depois baixar apenas o subconjunto necessário a cada fase.

### 3.3 Validação e teste

- **Teste fixo:** 500 imagens por país do split oficial de teste (**8.000 imagens** em 16 países), escolhidas com semente fixa.
- **Validação:** 500 imagens por país (8.000 no total), sorteadas do split oficial de treino com distribuição natural, para imitar o teste.
- **Separação (2026-11-13):** depois de sortear a validação, sai do conjunto de treino toda imagem a menos de **1 km** de qualquer imagem de validação (de qualquer país, por causa das fronteiras) e toda imagem da **mesma sequência** Mapillary de uma imagem de validação. São as mesmas regras que o OSV-5M aplicou entre treino e teste. Motivo: sem isso, metade da validação teria uma foto de treino a <100 m (resultados §1.3). Custo medido e simulação para uma V2 em resultados §1.2.
- O teto de 10.000 imagens/país refere-se às imagens de treino, além das de validação.
- Nunca usar o teste para escolha de hiperparâmetros, estratégia de balanceamento ou seleção de países com base no desempenho do modelo.
- Sempre avaliar com os **mesmos exemplos** para permitir comparações.
- No jogo, sortear países uniformemente e depois uma imagem do país no teste reservado; não exibir metadados geográficos na entrada do modelo.

Ferramentas: `scripts/build_manifests.py` (gera) e `scripts/verify_manifests.py` (verifica).

### 3.4 Diversidade e redundância

- A V1 usa sorteio simples dentro de cada país, ou seja, regiões com mais fotos (ex.: São Paulo) aparecem mais. Uma reponderação geográfica (ex.: peso pela raiz quadrada do tamanho da célula) fica como possível experimento futuro.
- Manter identificação da imagem, país, latitude/longitude, split, semente de seleção e origem dos dados nos manifestos.
- Os CSVs trazem colunas úteis: `quadtree_10_1000` (célula espacial), `sequence` e `creator_id` (grupos que podem causar vazamento) e `drive_side` (só para **análise**, nunca como entrada do modelo).
- **Não usar a coluna `drive_side` do OSV-5M** (errada para GB; resultados §1.4). Para análises de sentido do trânsito, usar a tabela própria em `configs/countries.yaml`.

### 3.5 Obtenção das imagens

- No Hugging Face, as imagens estão em zips: **98 shards de treino** (~2,5 GB cada, ~246 GB no total) e **5 de teste** (~9,4 GB). O dataset completo tem ~259 GB, o que é inviável no disco local. Os zips usam armazenamento sem compressão, e os países estão misturados entre os shards.
- **Método:** *HTTP range requests* (pedidos de apenas um trecho de bytes do arquivo), lendo só as imagens dos manifestos.
- Fluxo: (1) indexar uma vez o diretório central (o "sumário" no fim de cada zip) de todos os shards, gerando um mapa `id → (shard, posição, tamanho)` (`scripts/build_shard_index.py`); (2) baixar só os IDs de cada fase, com vários pedidos em paralelo (`scripts/download_images.py`); (3) verificar (`scripts/verify_images.py`). O endereço de CDN de cada zip é resolvido uma vez e reaproveitado, para não sobrecarregar o Hub.
- Riscos: limite de pedidos do servidor (*rate limit*), latência por pedido e dependência de internet em cada fase. Mitigação: novas tentativas com espera crescente e retomada de downloads interrompidos.
- A alternativa de baixar zips inteiros (~246 GB de tráfego para P2) foi descartada em 2026-11-13.
- Espaço estimado: P0 ≈ 140 MB, P1 ≈ 700 MB, P2 ≈ 1,4 GB, P4 ≈ 7 GB, validação e teste ≈ 350 MB cada.
- Licença: CC-BY-SA 4.0 (imagens do Mapillary).

**Política de armazenamento:**

| Item | Guardar? | Motivo |
|---|---|---|
| Imagens baixadas | Sim | Dado essencial |
| Manifestos (`data/manifests/`) | **Sim, obrigatório** | Registram split (treino/validação/teste), fase, coordenadas, célula e semente; sem eles não há reprodutibilidade e há risco de misturar teste no treino |
| Código e configurações | Sim (git) | Permitem refazer tudo do zero |
| `train.csv` / `test.csv` brutos (~3 GB) | Não, depois de gerar e verificar **todos** os manifestos (P0–P4, validação, teste) | Idênticos aos do Hugging Face (verificado); podem ser baixados de novo |
| Índice `id → shard` | Opcional | Reconstruível em minutos |

## 4. Experimento de balanceamento

**Pergunta:** balancear os países no treino melhora a qualidade do classificador em um jogo com probabilidades iguais de aparecer qualquer um dos 16 países?

| Configuração | Imagens de treino | Distribuição | Condição de comparação |
|---|---:|---|---|
| A — Proporcional | 16.000 | Aproximadamente proporcional à frequência original dos 16 países | Mesmo conjunto de classes e mesmo orçamento de 16.000 imagens |
| A + correção de prior | 16.000 (mesmo modelo de A) | Proporcional, mas na inferência subtrai-se `log(prior_treino)` dos logits | Sem retreino; separa o efeito do prior do efeito do aprendizado |
| B — Balanceada | 16.000 | 1.000 imagens por país | Mesmo modelo, protocolo e avaliação |

*Prior de treino* = fração de imagens de cada país no treino. Um modelo treinado com prior desigual tende a favorecer os países frequentes em imagens ambíguas, o que é prejudicial num jogo uniforme. Cada configuração será repetida com **3 sementes** para estimar a variação aleatória.

**Regra da configuração A (definida em 2026-11-13):** a alocação é proporcional à frequência de cada país no treino original, com um piso de 200 por país. Um país abaixo do piso recebe 200, e o restante é redistribuído proporcionalmente entre os outros; o arredondamento usa o método do maior resto, para somar exatamente 16.000. Com os 16 países atuais, o piso não é acionado:

| US | FR | RU | JP | AU | BR | GB | ES | CA | TH | ZA | MX | PT | NZ | TR | AR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6.776 | 1.346 | 1.236 | 1.163 | 901 | 782 | 765 | 537 | 469 | 416 | 297 | 297 | 287 | 253 | 244 | 231 |

As imagens de A são o início da mesma fila embaralhada de cada país usada nas fases P, então A e P compartilham imagens.

Após essa comparação, poderá ser estudada uma curva de aprendizado em conjuntos balanceados de 2k, 5k e 10k imagens/país. **Não confundir** ganho de quantidade de dados com ganho de balanceamento.

**Hipótese (não resultado):** um treino balanceado pode melhorar as métricas por país quando o jogo também é uniforme entre países.

## 5. Métricas

- **Accuracy** no teste balanceado (métrica principal de acerto do país).
- **Top-3 accuracy** (país correto entre os 3 mais prováveis; útil para o jogo e para confusões entre vizinhos).
- **Macro-F1** e **accuracy por país** (evitar mascarar classes fracas).
- **Matriz de confusão** (entender confusões geográficas).
- Custo prático: tempo de pré-processamento, extração de embeddings e treino; tamanho dos dados baixados.

Resultados de validação e de teste ficam separados em `GeoGuessr_AI_RESULTS.md`; o teste só é usado na avaliação final.

## 6. Modelo e interface — plano inicial sujeito a validação

O objetivo principal é **desenvolver e melhorar um modelo de reconhecimento de países**, não fazer uma comparação extensa de arquiteturas.

- **V0 — baseline educacional:** CNN pequena implementada e treinada do zero para validar todo o pipeline (concluído; não será otimizado).
- **Seleção do modelo principal:** avaliar um número reduzido de candidatos pré-treinados, inicialmente EfficientNet-B0 e StreetCLIP; comparar em validação consistente e escolher um para aprimorar.
- **Aprimoramento do escolhido:** aumentar os subconjuntos de dados, avaliar fine-tuning (quando aplicável), balanceamento e erros por país.
- **GPU:** há intenção de usar os recursos do DCE da CentraleSupélec, dependendo de o acesso ser autorizado.
- **Interface proposta:** Python + Streamlit, com imagem, palpite humano, probabilidades da IA, resposta correta e placar.

*Encoder congelado* significa utilizar pesos pré-treinados fixos e treinar somente o classificador; *fine-tuning* significa atualizar alguns ou todos os pesos do encoder. Essas são alternativas de treinamento, não módulos adicionais.

### 6.1 Extensão futura — interpretabilidade visual

Objetivo: exibir sobre a imagem um **heatmap de regiões influentes na previsão do modelo** e investigar se elas correspondem a pistas geográficas úteis (placas, linhas da estrada, vegetação etc.).

- Para CNNs, considerar Grad-CAM ou métodos semelhantes; para Transformers, técnicas apropriadas de atribuição/visualização.
- Examinar exemplos corretos e errados, inclusive confusões entre países visualmente parecidos.
- **Cuidado de interpretação:** heatmaps são aproximações de atribuição; uma região destacada não prova causalidade nem que o modelo compreenda semanticamente a pista.
- **Status:** objetivo de design, fora da V0; técnica exata depende da arquitetura selecionada.

### 6.2 Extensão futura — pistas típicas de jogadores

Investigar três grupos de pistas: **idioma/escrita em placas**, **sentido de circulação do trânsito** e **posição do Sol**. Duas perguntas diferentes poderão ser testadas:

1. **Aprendizado implícito:** o modelo já utiliza essas pistas sozinho? Investigar por análises de erros, atribuições e testes controlados (por exemplo, mascarar placas ou outras regiões, ou espelhar as imagens).
2. **Pistas explícitas:** fornecer atributos detectados por módulos auxiliares, quando a imagem realmente permitir inferi-los, e medir o ganho em validação usando um experimento de ablação comparável.

Uma foto isolada pode não permitir identificar o idioma, o sentido do trânsito ou o hemisfério com segurança. Usar a posição do Sol pode exigir orientação da câmera, horário e contexto; não utilizar coordenadas verdadeiras ou outros metadados que vazem a resposta do teste.

**Status:** extensão opcional, apenas após existir um modelo principal funcional. O resultado negativo também é informativo: pistas explícitas podem não melhorar um encoder que já as aprendeu implicitamente.

## 7. Ordem de execução

As etapas 0–6 rodam na máquina local (RTX 3050). O DCE só é necessário depois, para fine-tuning e conjuntos grandes. Os resultados de cada etapa ficam em `GeoGuessr_AI_RESULTS.md`.

- [x] **Etapa 0 — Estrutura:** repositório git, ambiente Python, pastas, `requirements.txt`, `.gitignore`. *Pronto:* ambiente funcional e primeiro commit. **Concluída em 2026-11-13.** O ambiente `.venv` reaproveita as bibliotecas já instaladas (`--system-site-packages`) para economizar disco; o `torchvision` com CUDA foi instalado dentro dele porque o global era só CPU. Verificação: `scripts/check_environment.py`.
- [x] **Etapa 1 — Países:** `scripts/count_eligible_countries.py` reproduz os elegíveis; fixar os 16 em `configs/countries.yaml`. *Pronto:* lista no YAML e neste documento. **Concluída em 2026-11-13.**
- [x] **Etapa 2 — Manifestos:** sorteio simples com semente fixa, validação separada por zona de 1 km e sequências, P0–P4 aninhados, teste fixo e `train_exp_a`. *Pronto:* o script de verificação não acusa duplicatas nem vazamento, e o aninhamento e as contagens estão corretos. **Concluída em 2026-11-13.**
- [x] **Etapa 3 — Índice e download:** `scripts/build_shard_index.py`, `scripts/download_images.py` e `scripts/verify_images.py`; baixar P0 + validação + teste (e depois P1). *Pronto:* todas as imagens abrem sem erro. **Concluída em 2026-11-13** (P1 baixado em 2026-11-14).
- [x] **Etapa 4 — Baseline V0:** CNN do zero (`scripts/train.py`, `configs/baseline_cnn.yaml`); P0 (smoke test) e depois P1. *Pronto:* pipeline completo com métricas na validação. **Concluída em 2026-11-14.** 2 workers por carregador por limitação de memória do Windows (resultados §3).
- [x] **Etapa 5 — Modelo principal:** embeddings com encoder congelado (EfficientNet-B0, StreetCLIP) + linear probe; zero-shot do StreetCLIP como referência. *Pronto:* escolha registrada com números de validação. **Concluída em 2026-11-14:** escolhido StreetCLIP + classificador linear (`scripts/extract_embeddings.py`, `scripts/train_linear_probe.py`, `scripts/zero_shot_streetclip.py`).
- [ ] **Etapa 6 — Balanceamento:** A, A + correção de prior e B, com 3 sementes. *Pronto:* resultados datados com média e variação.
- [ ] Analisar resultados antes de decidir expansão (P3/P4, fine-tuning no DCE).
- [x] Desenvolver interface simples de jogo. **Primeira versão em 2026-11-14** (`webapp/`), com o baseline e Grad-CAM. Ordem alterada: feita antes da Etapa 5; novos modelos entram só com uma nova exportação.
- [x] Adicionar heatmaps de atribuição ao modelo selecionado. **Feito em 2026-11-14:** Grad-CAM para CNNs e Grad-CAM adaptado a ViT para o StreetCLIP; os dois modelos estão no jogo (o StreetCLIP é o padrão).
- [ ] (Futuro) Avaliar pistas de jogadores com testes de ablação e, se pertinente, módulos explícitos.

## 8. Perguntas ainda abertas

1. ~~Quais serão os 16 países?~~ Resolvido em 2026-11-13 (ver 3.1).
2. ~~Qual regra de diversidade espacial adotaremos na seleção das imagens?~~ Sorteio simples na V1 (2026-11-13).
3. ~~Qual será o tamanho e a separação espacial do conjunto de validação?~~ 500/país, zona de 1 km + sequências (2026-11-13).
4. ~~Qual mínimo por país impor no treino proporcional (experimento A)?~~ Piso de 200 (2026-11-13).
5. Após os experimentos iniciais, vale expandir o número de imagens por país?
6. ~~Qual técnica de heatmap é compatível com o modelo que for escolhido?~~ Grad-CAM adaptado a ViT, com remoção de tokens fora da escala e suavização (2026-11-14).
7. Como medir se pistas de idioma, trânsito e Sol foram aprendidas implicitamente, antes de adicioná-las explicitamente?

## 9. Referências e insumos

- [OSV-5M — página do projeto](https://osv5m.github.io/)
- [OSV-5M — dataset no Hugging Face](https://huggingface.co/datasets/osv5m/osv5m)
- Metadados locais: `data/raw/train.csv` e `data/raw/test.csv` (não versionar arquivos grandes no Git).
- Arquivos de uma análise preliminar anterior: `osv5m_distribuicao_por_pais.csv`, `osv5m_paises_com_1000_treino_100_teste.csv` e gráfico dos 25 maiores países.

Verificar licença e requisitos de atribuição do dataset e das imagens antes de publicar a aplicação.

## 10. Histórico de decisões

| Data | Alteração |
|---|---|
| 2026-11-13 | Criado documento de planejamento V1 com classificação de país, 16 classes, OSV-5M e escala progressiva de 200 a 10.000 imagens por país. |
| 2026-11-13 | Atualizado o plano de modelos: CNN própria inicial, breve seleção de candidatos e foco posterior no modelo escolhido; acesso ao DCE em solicitação. Adicionados heatmaps e estudo de pistas de jogadores como extensões futuras. |
| 2026-11-13 | Adicionada top-3 accuracy. Verificado o formato de download do OSV-5M e definida a leitura parcial remota dos zips (seção 3.5). Registrado o hardware local. |
| 2026-11-13 | Verificado que os países estão misturados entre os shards. Definidos o modo de download principal (`range`), o plano B (`full-zip`) e a política de armazenamento. Adicionado o braço "A + correção de prior" com 3 sementes. Seção 7 reescrita como etapas 0–6 com critérios de conclusão. |
| 2026-11-13 | Etapa 0 concluída: repositório git, estrutura de pastas, `.venv`, `configs/data.yaml` e verificação do ambiente (GPU ok). CSVs movidos para `data/raw/`. |
| 2026-11-13 | Etapa 1 concluída: 38 elegíveis reproduzidos; 16 países fixados em `configs/countries.yaml` (PL trocada por NZ). Encontrado erro na coluna `drive_side` do OSV-5M para GB. |
| 2026-11-13 | Etapa 2 concluída. Decididos: sorteio simples dentro do país; validação de 500/país com zona de 1 km e exclusão de sequências; piso de 200 no experimento A. Manifestos gerados, verificados e reproduzíveis. |
| 2026-11-13 | Etapa 3 concluída: índice `id → shard` e download por *range requests* de P0 + validação + teste (19.200 imagens, 854 MB, 0 falhas). |
| 2026-11-13 | Removido o modo de download por zip inteiro (plano B), que não foi usado nem testado. |
| 2026-11-14 | Mantido o OSV-5M sem filtro de qualidade. Definido o pré-processamento do baseline (224×224, recorte quadrado, sem espelhamento, melhor época pela validação). Etapa 4 concluída (baseline 47,8% na validação). |
| 2026-11-14 | Documentação dividida em dois arquivos: planos e decisões (este) e resultados e comentários (`GeoGuessr_AI_RESULTS.md`). |
| 2026-11-14 | Etapa 5 concluída: EfficientNet-B0 + linear 45,8%, StreetCLIP zero-shot 84,3%, StreetCLIP + linear 90,7% (validação). Modelo principal: StreetCLIP + linear. Critério e protocolo fixados antes dos resultados. |
| 2026-11-14 | StreetCLIP + linear adicionado ao jogo (modelo padrão do menu), com Grad-CAM adaptado a ViT. |
| 2026-11-14 | Grad-CAM no baseline. Jogo web antecipado para antes da Etapa 5: FastAPI + JavaScript puro + Leaflet, previsões pré-calculadas, 10 rodadas, nomes dos países, mapa do local real, imagens de validação. |

---

**Regra de manutenção:** após cada decisão, atualizar neste documento as seções **Decisões tomadas**, **Perguntas ainda abertas** e **Histórico de decisões**. Após cada medição ou experimento, registrar o resultado datado em `GeoGuessr_AI_RESULTS.md` (painel + seção da etapa). Hipóteses devem permanecer explicitamente marcadas como hipóteses.
