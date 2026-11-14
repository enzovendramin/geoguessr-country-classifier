# Jogo web — GeoGuessr AI

Partidas de 10 rodadas: o jogador adivinha o país de uma foto de rua e compara com o palpite da IA, com as probabilidades, o heatmap (onde a IA olhou) e o local real no mapa.

## Como funciona

```
scripts/export_game_predictions.py  →  outputs/game/   →  webapp/backend (FastAPI)  →  webapp/frontend (navegador)
   (roda cada modelo uma vez,            (probabilidades,       (só lê e entrega              (HTML/CSS/JavaScript:
    fora do site)                         heatmaps, imagens)     os dados)                     lógica do jogo)
```

Nenhum modelo roda dentro do site: tudo é pré-calculado. Por isso o servidor é leve e responde na hora.

## Rodar

Na raiz do projeto, com o ambiente `.venv` ativado:

```bash
# 1. Pré-calcular as previsões de um modelo (uma vez por modelo)
python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_baseline_cnn_p1 --key baseline_cnn --name "Baseline CNN (from scratch)"
python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_probe_streetclip_p1 --key streetclip_probe --name "StreetCLIP + linear probe"

# 2. Ligar o servidor
python webapp/backend/main.py
```

Abrir http://127.0.0.1:8000 no navegador. A documentação interativa da API fica em http://127.0.0.1:8000/docs. Para desligar: `Ctrl+C` no terminal.

**Imagens do jogo:** durante o desenvolvimento, o jogo usa o conjunto de **validação**. O conjunto de teste fica reservado para a avaliação final (exportar com `--split test` e ligar o servidor com a variável `GAME_SPLIT=test`).

## Adicionar um modelo

Rodar o passo 1 com outro `--run`, `--key` e `--name`. O modelo aparece no menu do jogo; nada no site precisa mudar.

## Estrutura

| Arquivo | Papel |
|---|---|
| `backend/main.py` | Servidor FastAPI: rotas `/api/config`, `/api/new-game`, `/api/images/{id}`, `/api/answer`, `/api/heatmaps/{modelo}/{id}.png` e os arquivos da página |
| `frontend/index.html` | Estrutura da página (telas de início, jogo e fim) |
| `frontend/app.js` | Lógica do jogo (rodadas, placar, chamadas à API, mapa) |
| `frontend/style.css` | Visual |
| `frontend/vendor/leaflet/` | Biblioteca de mapas Leaflet 1.9.4 (licença BSD-2), mapas do OpenStreetMap |
