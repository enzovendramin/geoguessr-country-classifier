"use strict";

// Game state, kept in the browser. The server only provides data.
const state = {
  config: null,        // countries, models, number of rounds (from /api/config)
  names: {},           // country code -> name shown
  model: null,         // key of the model chosen for this game
  rounds: [],          // image ids of the game
  index: 0,            // current round (0-based)
  playerScore: 0,
  aiScore: 0,
  history: [],         // one entry per finished round
  answered: false,
};
let map = null;
let marker = null;

const $ = (id) => document.getElementById(id);
const countryName = (code) => state.names[code] ?? code;

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function showError(error) {
  $("error").textContent = `Erro: ${error.message}. O servidor está rodando?`;
  $("error").hidden = false;
}

function show(screenId) {
  for (const id of ["start-screen", "game-screen", "end-screen"]) $(id).hidden = id !== screenId;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---------- Setup ----------

async function init() {
  state.config = await api("/api/config");
  for (const c of state.config.countries) state.names[c.code] = c.name;

  const select = $("model-select");
  for (const m of state.config.models) {
    const option = element("option", null, `${m.name} — ${(m.val_accuracy * 100).toFixed(1)}% de acerto na validação`);
    option.value = m.key;
    select.append(option);
  }
  $("split-note").textContent = state.config.split === "val"
    ? "Fotos do conjunto de validação (o conjunto de teste fica reservado para a avaliação final)."
    : "Fotos do conjunto de teste.";
  if (state.config.models.length === 0) {
    $("start-button").disabled = true;
    $("split-note").textContent = "Nenhum modelo exportado. Rode scripts/export_game_predictions.py.";
  }

  const grid = $("country-buttons");
  for (const c of state.config.countries) {
    const button = element("button", "country", c.name);
    button.dataset.code = c.code;
    button.addEventListener("click", () => guess(c.code).catch(showError));
    grid.append(button);
  }

  $("start-button").addEventListener("click", () => startGame().catch(showError));
  $("next-button").addEventListener("click", nextRound);
  $("restart-button").addEventListener("click", () => show("start-screen"));
}

// ---------- Game flow ----------

async function startGame() {
  state.model = $("model-select").value;
  const game = await api("/api/new-game");
  Object.assign(state, { rounds: game.rounds, index: 0, playerScore: 0, aiScore: 0, history: [] });
  show("game-screen");
  showRound();
}

function showRound() {
  state.answered = false;
  const imageId = state.rounds[state.index];
  $("round-label").textContent = `Rodada ${state.index + 1} de ${state.rounds.length}`;
  $("photo").src = `/api/images/${imageId}`;
  $("result").hidden = true;
  $("question").hidden = false;
  for (const button of document.querySelectorAll(".country")) {
    button.disabled = false;
    button.classList.remove("correct", "wrong");
  }
  updateScore();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function guess(code) {
  if (state.answered) return;
  state.answered = true;
  const imageId = state.rounds[state.index];
  const answer = await api("/api/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: imageId, model: state.model }),
  });

  const playerCorrect = code === answer.country;
  const aiCorrect = answer.model_guess === answer.country;
  state.playerScore += playerCorrect ? 1 : 0;
  state.aiScore += aiCorrect ? 1 : 0;
  state.history.push({ country: answer.country, player: code, ai: answer.model_guess });

  for (const button of document.querySelectorAll(".country")) {
    button.disabled = true;
    if (button.dataset.code === answer.country) button.classList.add("correct");
    else if (button.dataset.code === code) button.classList.add("wrong");
  }

  renderVerdict(answer, code, playerCorrect, aiCorrect);
  renderBars(answer.model_top3, answer.country);
  $("heatmap").src = `/api/heatmaps/${state.model}/${imageId}.png`;
  $("place").textContent = [answer.place, countryName(answer.country)].filter(Boolean).join(", ");
  $("next-button").textContent = state.index + 1 < state.rounds.length ? "Próxima rodada →" : "Ver resultado final";
  $("question").hidden = true;
  $("result").hidden = false;
  updateScore();
  showMap(answer.latitude, answer.longitude);
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function nextRound() {
  state.index += 1;
  if (state.index < state.rounds.length) showRound();
  else showEnd();
}

function showEnd() {
  const { playerScore, aiScore } = state;
  const outcome = playerScore > aiScore ? "Você venceu!" : playerScore < aiScore ? "A IA venceu!" : "Empate!";
  $("final-score").textContent = `Você ${playerScore} × ${aiScore} IA — ${outcome}`;
  const body = $("summary").querySelector("tbody");
  body.replaceChildren();
  state.history.forEach((round, i) => {
    const row = element("tr");
    row.append(element("td", null, String(i + 1)), element("td", null, countryName(round.country)));
    for (const guessCode of [round.player, round.ai]) {
      const ok = guessCode === round.country;
      row.append(element("td", ok ? "ok" : "ko", `${ok ? "✔" : "✘"} ${countryName(guessCode)}`));
    }
    body.append(row);
  });
  show("end-screen");
}

// ---------- Rendering helpers ----------

function updateScore() {
  $("player-score").textContent = state.playerScore;
  $("ai-score").textContent = state.aiScore;
}

function renderVerdict(answer, code, playerCorrect, aiCorrect) {
  const verdict = $("verdict");
  verdict.replaceChildren();
  verdict.append("Resposta certa: ", element("strong", null, countryName(answer.country)));
  const line = element("span", "guesses");
  line.append(
    element("span", playerCorrect ? "ok" : "ko", `Você: ${playerCorrect ? "✔" : "✘"} ${countryName(code)}`),
    element("span", aiCorrect ? "ok" : "ko", `IA: ${aiCorrect ? "✔" : "✘"} ${countryName(answer.model_guess)}`),
  );
  verdict.append(line);
}

function renderBars(top3, trueCountry) {
  const container = $("ai-bars");
  container.replaceChildren();
  for (const { code, probability } of top3) {
    const row = element("div", "bar-row" + (code === trueCountry ? " is-true" : ""));
    const track = element("div", "bar-track");
    const fill = element("div", "bar-fill");
    fill.style.width = `${(probability * 100).toFixed(1)}%`;
    track.append(fill);
    row.append(element("span", "bar-label", countryName(code)), track,
               element("span", "bar-value", `${Math.round(probability * 100)}%`));
    container.append(row);
  }
}

function showMap(latitude, longitude) {
  if (!map) {
    map = L.map("map", { worldCopyJump: true });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);
  }
  // The map container was hidden until now: Leaflet must recompute its size.
  setTimeout(() => {
    map.invalidateSize();
    map.setView([latitude, longitude], 5);
    if (marker) marker.setLatLng([latitude, longitude]);
    else marker = L.marker([latitude, longitude]).addTo(map);
  }, 0);
}

init().catch(showError);
