# GeoGuessr AI — Resultados e comentários

> **Última atualização:** 2026-11-14  
> Este documento registra **medições, resultados de experimentos e comentários**. Planos, regras e decisões ficam em [GeoGuessr_AI_PROJECT.md](GeoGuessr_AI_PROJECT.md).  
> **Regras:** todo resultado é datado; resultados de **validação** e de **teste** ficam sempre separados (o teste só é usado na avaliação final); hipóteses ficam explicitamente marcadas como hipóteses.

## Painel de resultados

Resumo de todos os treinos avaliados. Acaso com 16 países: 6,25%.

| Data | Treino | Modelo | Dados de treino | Avaliado em | Accuracy | Top-3 | Macro-F1 | Pasta |
|---|---|---|---|---|---:|---:|---:|---|
| 2026-11-14 | Smoke test | CNN do zero (1,18 M) | P0 (3.200), 2 épocas | validação | 13,7% | 31,5% | 0,115 | (descartável) |
| 2026-11-14 | Baseline V0 | CNN do zero (1,18 M) | P1 (16.000), 30 épocas | validação | **47,8%** | **72,4%** | **0,474** | `outputs/runs/2026-11-14_baseline_cnn_p1/` |
| 2026-11-14 | Etapa 5 | EfficientNet-B0 congelada + linear (C = 0,003) | P1 (16.000) | validação | 45,8% | 71,4% | 0,456 | `outputs/runs/2026-11-14_probe_efficientnet_b0_p1/` |
| 2026-11-14 | Etapa 5 | StreetCLIP zero-shot | nenhum | validação | 84,3% | 97,2% | 0,842 | `outputs/runs/2026-11-14_zero_shot_streetclip/` |
| 2026-11-14 | Etapa 5 ★ | **StreetCLIP congelado + linear (C = 0,01)**, modelo principal | P1 (16.000) | validação | **90,7%** | **98,6%** | **0,907** | `outputs/runs/2026-11-14_probe_streetclip_p1/` |

---

## 1. Dados

### 1.1 Elegibilidade dos países (2026-11-13)

- `scripts/count_eligible_countries.py` reproduziu a análise anterior: **38 países elegíveis** (≥10.000 treino e ≥500 teste) entre os 225 presentes no treino.
- Contagens completas em `outputs/eligible_countries.csv` e `outputs/country_counts.csv`, incluindo duas medidas de cobertura geográfica: número de células espaciais (`train_cells`) e fração das fotos na célula mais cheia (`top_cell_share`).
- Países muito concentrados: PE (26% das fotos numa célula), OM, CL, EC, MA (>14%).

### 1.2 Manifestos e separação treino/validação (2026-11-13)

- Os manifestos foram verificados por `scripts/verify_manifests.py`: todas as checagens passaram (contagens, aninhamento, nenhuma imagem duplicada entre conjuntos, nenhuma foto de treino a <1 km da validação, nenhuma sequência compartilhada).
- **Reprodutível:** uma segunda geração produziu arquivos idênticos (mesmo hash).
- A regra do OSV-5M também se confirmou nos nossos dados: nenhuma foto de treino ou de validação está a <1 km de uma foto de teste.
- **Custo da separação** (fotos removidas do conjunto de treino disponível): AR 34%, TR 28%, ZA 27%, NZ 25%, PT 22%… até US 1%. Todos os 16 países continuam com ≥27 mil fotos disponíveis (P4 precisa de 10 mil).
- **Simulação para uma futura V2 com os 38 elegíveis:** a perda é quase fixa por país (~7 a 14 mil fotos), independentemente do tamanho, e adicionar países quase não altera a perda dos demais (GB perdeu só 26 fotos a mais por causa da validação da Irlanda). Com sequência + 1 km, 31 dos 38 mantêm ≥10 mil fotos; MA, BO e PE não chegariam ao P4; TN, VN, EC e OM não chegariam nem só com a exclusão de sequências.

### 1.3 Vazamento que existiria sem separação (2026-11-13)

Medido sorteando a validação diretamente do treino, sem nenhuma remoção:

| Distância até a foto de treino mais próxima | % das fotos de validação |
|---|---:|
| < 50 m | 24% |
| < 100 m | 51% |
| < 500 m | 95% |

E **89%** das fotos de validação teriam outras fotos **da mesma sequência** no treino. Conclusão: o split de treino do OSV-5M contém várias fotos por sequência (a garantia do OSV-5M vale só entre treino e teste). Isso justificou a regra de separação (ver decisões).

### 1.4 Problemas encontrados no OSV-5M

- **`drive_side` errado para o Reino Unido** (2026-11-13): todas as 137.648 fotos de GB estão marcadas como mão direita (`0`), em todas as regiões (Inglaterra, Escócia, País de Gales, Irlanda do Norte). IE, JP, AU, IN etc. estão corretos.
- As URLs `thumb_original_url` dos CSVs são links temporários do CDN, provavelmente expirados.

### 1.5 Download e imagens (2026-11-13/14)

- **Índice:** as 176.000 imagens dos manifestos foram encontradas nos zips (índice de 5 MB, 58 s). O número de imagens nos zips bate exatamente com os CSVs (4.894.684 treino; 210.122 teste). As imagens de treino de qualquer fase estão espalhadas pelos 98 zips (países misturados entre shards, confirmado também no treino).
- **Download por *range requests*:** P0 + validação + teste = 19.200 imagens, 854 MB, ~7,5 min, 0 falhas; P1 completo (16.000) em seguida. Tráfego praticamente igual ao tamanho das imagens (877 KB transferidos para 874 KB num teste com 20 imagens). Velocidade limitada pela conexão (~1,4 MB/s).
- **Resoluções:** todas com 512 px de altura; larguras principais 682 (4:3) e 910 (16:9). A proporção 4:3 é mais comum no teste (51%) do que no P0 (44%), por isso se usa recorte quadrado (ver decisões).
- **Qualidade visual** (amostra de 40 fotos de validação, contagem a olho): ~55–60% razoavelmente limpas; ~25% com capô/painel do carro ou reflexo do para-brisa; ~15% com defeitos fortes (sol estourado, cor alterada, borrão de movimento, **textos sobrepostos pela dashcam** com data/hora e às vezes coordenadas). A origem é Mapillary: dashcams e celulares atrás do para-brisa. Os textos sobrepostos são um possível atalho para o modelo (estilo de dashcam por país), a investigar se aparecer nos heatmaps.

---

## 2. Experimentos

### 2.1 Etapa 4 — Baseline V0: CNN treinada do zero (2026-11-14)

**Configuração** (`configs/baseline_cnn.yaml`): CNN de 4 blocos convolucionais (32→64→128→256 filtros), média global e camada linear; 1,18 M de parâmetros. Imagem reduzida a 256 px de altura e recortada em 224×224 (aleatório no treino, central na avaliação); variação leve de cor; **sem espelhamento**. AdamW, taxa de aprendizado 0,001 com decaimento cosseno até zero, 30 épocas, lotes de 64, precisão mista. Pesos da época com melhor accuracy de validação.

**Smoke test (P0, 2 épocas):** pipeline completo funcionou e gerou todos os arquivos; accuracy de validação 13,7%.

**Resultado em P1** (16.000 imagens de treino, 1.000/país; 33,4 min, ~66 s/época, GPU a 99%):

| Métrica (validação, melhor época = 27) | Valor |
|---|---:|
| Accuracy | **47,8%** |
| Top-3 accuracy | **72,4%** |
| Macro-F1 | **0,474** |
| Acaso | 6,25% |

O resultado ficou acima do palpite feito antes do treino (20–35%).

**Curvas de aprendizado** (`learning_curves.png`):
- Treino e validação andam juntos o tempo todo (ao final, treino 47,5% e validação 47,7%): **sem overfitting**.
- A validação às vezes fica acima do treino porque a métrica de treino é medida com augmentation e dropout ligados, e é a média da época inteira.
- O achatamento final vem da taxa de aprendizado chegando a zero, não de um limite do modelo. **Hipótese:** o modelo está em *underfitting* (pequeno e/ou pouco treinado); mais épocas, uma rede maior ou mais dados (P2) devem melhorar.

**Acurácia por país** (`per_country_val.csv`):

| País | Acc. | País | Acc. | País | Acc. | País | Acc. |
|---|---:|---|---:|---|---:|---|---:|
| ZA | 66% | NZ | 61% | AR | 49% | US | 40% |
| AU | 66% | GB | 49% | CA | 46% | FR | 39% |
| TH | 63% | RU | 49% | TR | 45% | ES | 34% |
| JP | 62% | | | BR | 42% | MX | 33% |
| | | | | | | PT | **24%** |

**Matriz de confusão** (`confusion_matrix_val.png`): os erros seguem a geografia.
- América do Norte: US → CA 15%, CA → US 16%.
- América Latina: MX, BR e AR se confundem entre si (6–11%).
- Ibéria e Mediterrâneo: PT → ES 14%, FR 10%, TR 10%; ES → PT 11%, TR 11%, FR 10%.
- Paisagens frias: RU → CA 9%.
- Mão inglesa: NZ → GB 9%, GB → NZ 8%, JP → GB 7%.
- Surpresa: AU × NZ se confundem só 6% em cada direção; NZ é mais confundida com GB.

**Comentários e hipóteses:**
- **Os 5 países com melhor acurácia são todos de mão inglesa fora da Europa** (ZA, AU, TH, JP, NZ), e as confusões entre países de mão inglesa sugerem que o sentido do trânsito funciona como pista (reduz 16 opções para 6). Explicação alternativa ou complementar: paisagens distintas (interior árido de AU/ZA, vegetação tropical de TH, marcações amarelas/laranja do JP). **Não comprovado**; o teste de espelhamento previsto nas extensões responderia.
- **Portugal é o pior (24%)** por semelhança com ES, FR e TR, e não por falta de dados (P1 é balanceado: 1.000 imagens por país).
- O baseline cumpre o papel: o pipeline é confiável, os erros fazem sentido e há um número de referência (**47,8%**) que os modelos pré-treinados precisam superar.

**Grad-CAM do baseline (2026-11-14)** (`scripts/gradcam_examples.py`; `gradcam_mean.png` e `gradcam_examples.png` na pasta do treino). Mapa do país previsto no último bloco convolucional (14×14), na validação:
- **Mapa médio sobre as 8.000 imagens:** a importância se concentra na **faixa inferior-central** (estrada, marcações e acostamento), com pico um pouco à esquerda do centro. Por terço da imagem: céu/topo **20%**, meio **37%**, baixo **43%**. O céu quase não é usado.
- **Exemplos (2 por país):** a maioria dos mapas cai sobre **marcações da estrada** (faixas centrais e laterais), **linha de árvores/vegetação no horizonte** e **postes**.
- **Indício de atalho:** as duas previsões mais confiantes da amostra (RU → RU com 98% e 91%) concentram a atenção numa **faixa horizontal na parte de baixo**, com cara de painel/capô do carro. **Hipótese:** o modelo associa o tipo de dashcam/carro visível à Rússia. A amostra é pequena (32 imagens): é preciso confirmar com mais exemplos, por exemplo medindo a importância da faixa inferior por país.
- Nenhum texto sobreposto de dashcam apareceu na amostra; a hipótese desse atalho segue em aberto.
- O pico à esquerda do centro coincide com a posição da linha central da pista em países de mão direita (maioria dos 16). **Hipótese** a examinar junto com o teste de espelhamento.
- Limite: com 14×14 de resolução, o mapa indica regiões, não objetos finos (não dá para afirmar que o modelo "lê" placas).

### 2.2 Etapa 5 — Modelos pré-treinados (2026-11-14)

**Protocolo** (decidido antes dos resultados; ver decisões): encoder congelado, embeddings extraídos uma vez (`scripts/extract_embeddings.py`), classificador linear (`scripts/train_linear_probe.py`: padronização + regressão logística multinomial, regularização C escolhida na validação) treinado em P1 (16.000) e avaliado na validação (8.000). Critério de escolha: maior accuracy; diferença < 1 p.p. → o mais leve.

**EfficientNet-B0 (ImageNet) + classificador linear:** embeddings de 1.280 números; extração das 24.000 imagens em ~1 min.

| C | Acc. treino | Acc. validação |
|---:|---:|---:|
| 0,001 | 57,3% | 44,6% |
| **0,003** | 64,7% | **45,8%** |
| 0,01 | 71,3% | 44,7% |
| 0,03 | 75,8% | 42,4% |
| 0,1 | 79,3% | 40,4% |
| 1 | 83,8% | 37,7% |

Melhor (C = 0,003): accuracy **45,8%**, top-3 **71,4%**, macro-F1 **0,456**, ou seja, **abaixo do baseline treinado do zero (47,8%)**. Com menos regularização, o classificador decora o treino (até 84%) e piora na validação. **Interpretação (hipótese):** os embeddings do ImageNet descrevem objetos (animais, veículos, utensílios), e não as pistas de país (vegetação, marcações, estilo das estradas); uma CNN pequena treinada para a tarefa extrai pistas mais úteis do que um encoder genérico congelado. Por país, a mesma ordem do baseline: TH/JP/AU/ZA/NZ no topo (55–59%), PT/FR/ES embaixo (32–34%).

**StreetCLIP + classificador linear:** embeddings de 768 números (espaço comum imagem/texto do CLIP); extração a ~28 imagens/s (24.000 imagens em ~14 min; 1,7 GB de memória de GPU).

| C | Acc. treino | Acc. validação |
|---:|---:|---:|
| 0,001 | 91,9% | 90,1% |
| 0,003 | 93,2% | 90,6% |
| **0,01** | 95,4% | **90,7%** |
| 0,03 | 97,1% | 90,4% |
| 0,1 | 98,6% | 89,6% |
| 1 | 99,8% | 88,2% |

Melhor (C = 0,01): accuracy **90,7%**, top-3 **98,6%**, macro-F1 **0,907**: **+42,9 pontos sobre o baseline**. O resultado é estável em toda a faixa de C (88–91%).

**StreetCLIP zero-shot** (`scripts/zero_shot_streetclip.py`; nenhum treino nos nossos dados, rótulos = nomes dos países): accuracy **84,3%**, top-3 **97,2%**, macro-F1 **0,842**. O classificador linear treinado em P1 acrescenta +6,4 pontos, principalmente nos países fracos do zero-shot: PT 56% → 79%, AR 69% → 89%, ES 67% → 75%.

**Acurácia por país (StreetCLIP + linear):**

| País | Acc. | País | Acc. | País | Acc. | País | Acc. |
|---|---:|---|---:|---|---:|---|---:|
| TH | 97% | JP | 96% | CA | 91% | AR | 89% |
| AU | 97% | NZ | 96% | US | 90% | BR | 88% |
| ZA | 96% | RU | 95% | MX | 90% | FR | 88% |
| GB | 96% | | | TR | 89% | PT | 79% |
| | | | | | | ES | **75%** |

**Confusões que restam** (`confusion_matrix_val.png`): praticamente só entre vizinhos: **ES ↔ PT** (12% e 11%), **US ↔ CA** (5% e 6%), **FR ↔ ES** (6% em cada direção). O resto da matriz é quase só a diagonal.

**Escolha do modelo principal (aplicando o critério fixado antes):** StreetCLIP + classificador linear (90,7%) contra EfficientNet-B0 + linear (45,8%): diferença de 44,9 pontos, muito acima do limite de 1 ponto. **Escolhido: StreetCLIP + classificador linear.**

**Ressalvas e comentários:**
- **Possível sobreposição com o pré-treino** (ver decisões): os dados de pré-treino do StreetCLIP não foram divulgados. Se incluírem fotos do Mapillary, parte das nossas imagens de validação (e de teste) pode ter sido vista no pré-treino, o que inflaria os números. Não há como verificar. O zero-shot já em 84% é compatível tanto com um modelo realmente bom quanto com alguma sobreposição.
- A escolha de C e a seleção do modelo usaram a validação; o número de validação tende a ser um pouco otimista. O teste dirá o valor final.
- O ganho enorme do StreetCLIP sobre a EfficientNet mostra que **o pré-treino específico para geolocalização** é o que importa, não o pré-treino em si.
- Ainda há margem de melhoria justamente nos pares difíceis escolhidos de propósito (ES × PT, US × CA).
- **Teste de data de captura (2026-11-14):** buscando sinal de memorização, comparou-se a acurácia por ano de captura. O OSV-5M termina em 31/12/2022, então não há fotos posteriores ao StreetCLIP. Antes de 2022: 90,7% (±0,7, n = 7.521); em 2022: 90,2% (±2,7, n = 479). Sem diferença, mas **inconclusivo** (a data de corte do pré-treino é desconhecida). Um teste definitivo exigiria fotos novas (pós-2023) baixadas do Mapillary.

**Heatmaps do StreetCLIP (2026-11-14)** (Grad-CAM adaptado a ViT, ver decisões):
- A primeira versão saiu quase vazia, com pontos isolados no céu. Medido: cerca de **3 tokens por imagem com norma 10–20× a mediana**, em todas as camadas finais, fenômeno conhecido em ViTs grandes (*Vision Transformers Need Registers*, Darcet et al., 2023). Eles dominavam a normalização.
- Correções: zerar os tokens com norma > 3× a mediana e suavizar o mapa (gaussiana de ~1 pedaço). O resultado mostra regiões legíveis.
- O Grad-CAM do modelo em PyTorch reproduz as previsões do classificador do scikit-learn (mesmo país em 16/16 imagens; diferença máxima de probabilidade de 0,3 p.p., por causa da precisão de 16 bits). Calcular o gradiente só a partir do último bloco reduziu a memória de GPU de 10,2 GB para 1,6 GB.
- **Impressão qualitativa (hipótese, poucas imagens):** o StreetCLIP destaca mais o **entorno da estrada** (vegetação, prédios, postes, muros, horizonte), enquanto o baseline destacava sobretudo o asfalto, as faixas e o capô. A confirmar com uma análise quantitativa, como o mapa médio por terço da imagem feito para o baseline.

### 2.3 Etapa 6 — Experimento de balanceamento

*Pendente.*

---

## 3. Observações técnicas

- **Memória no Windows (2026-11-14):** cada processo auxiliar do DataLoader carrega sua própria cópia do PyTorch (~2 GB reservados; o processo principal reserva ~5,8 GB). Com 8 workers de treino + 8 de validação, o limite de memória do Windows estourou (`RuntimeError: bad allocation`). Solução: 2 workers por carregador. O arquivo de paginação do Windows é gerenciado automaticamente e cresce durante o treino (de 8,7 para 9,5 GB).
- **Decodificação JPEG em meia resolução** (*draft mode* do Pillow): 855 contra 433 imagens/s por processo, sem alterar o resultado, porque a imagem seria reduzida a 256 px de altura de qualquer forma.
- Com essas mudanças, o treino passou a ser limitado pela GPU (99% de uso), não pela leitura das imagens.
- **Download duplicado do StreetCLIP evitado (2026-11-14):** o repositório só tem `pytorch_model.bin`; ao carregar, a `transformers` 4.57 procurou uma versão *safetensors* numa *pull request* automática (não oficial) do Hub e começou a baixar mais 1,7 GB. Solução: `from_pretrained(..., use_safetensors=False)`, que carrega o arquivo oficial de forma segura (`weights_only`). Também é desligada a importação do TensorFlow (`USE_TF=0`), instalado globalmente e desnecessário.

## 4. Pontos para a análise final

- Verificar a hipótese do sentido do trânsito (teste de espelhamento) e se os textos sobrepostos das dashcams viram atalho.
- Verificar o possível atalho do painel/capô do carro (visto no Grad-CAM em previsões muito confiantes da Rússia).
- Ganho do pré-treino: baseline 47,8% → EfficientNet (ImageNet) 45,8% → StreetCLIP zero-shot 84,3% → StreetCLIP + linear 90,7%. Discutir o papel do pré-treino específico de domínio e a ressalva de possível sobreposição com os dados de pré-treino.
- Acompanhar Portugal e o grupo ES/PT/FR/TR nos próximos modelos.
- O baseline está em *underfitting*: anotar que ele não foi otimizado de propósito, por ser só o baseline educacional.
