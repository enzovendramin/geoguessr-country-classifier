# GeoGuessr AI

Classificação do país de uma imagem de rua (dataset OSV-5M) e jogo para comparar palpites humanos e da IA.

- Planos e decisões: [GeoGuessr_AI_PROJECT.md](GeoGuessr_AI_PROJECT.md)
- Resultados e comentários: [GeoGuessr_AI_RESULTS.md](GeoGuessr_AI_RESULTS.md)

## Estrutura

```
configs/     decisões fixas (regras de dados, lista de países)
data/        metadados, manifestos, índice e imagens (fora do git)
scripts/     programas executados em cada etapa
src/         código reutilizável (pacote geoguessr_ai)
notebooks/   explorações e gráficos
outputs/     resultados e modelos treinados (fora do git)
webapp/      jogo web (FastAPI + HTML/CSS/JavaScript), ver webapp/README.md
```

## Instalação

```bash
python -m venv .venv --system-site-packages
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -e .
python scripts/check_environment.py
```

Os metadados `train.csv` e `test.csv` do [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m) vão em `data/raw/`.
