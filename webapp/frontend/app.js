"use strict";

// Game state, kept in the browser. The server only provides data.
const state = {
  config: null,        // countries, models, number of rounds (from /api/config)
  names: {},           // country code -> name shown
  model: null,         // key of the model chosen for this game
  rounds: [],          // image ids of the game
  index: 0,            // current round (0-based)
  playerScore: 0,
  modelScore: 0,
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
  $("error").textContent = `Error: ${error.message}. Is the server running?`;
  $("error").hidden = false;
}

function show(screenId) {
  for (const id of ["start-screen", "game-screen", "end-screen", "photo-screen"]) $(id).hidden = id !== screenId;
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
    const option = element("option", null, `${m.name} — ${(m.val_accuracy * 100).toFixed(1)}% validation accuracy`);
    option.value = m.key;
    select.append(option);
  }
  $("split-note").textContent = state.config.split === "val"
    ? "Photos from the validation set (the test set is kept for the final evaluation)."
    : "Photos from the test set.";
  if (state.config.models.length === 0) {
    $("start-button").disabled = true;
    $("split-note").textContent = "No model exported yet. Run scripts/export_game_predictions.py.";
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
  setupPhotoMode();
}

// ---------- Game flow ----------

async function startGame() {
  state.model = $("model-select").value;
  const game = await api("/api/new-game");
  Object.assign(state, { rounds: game.rounds, index: 0, playerScore: 0, modelScore: 0, history: [] });
  show("game-screen");
  showRound();
}

function showRound() {
  state.answered = false;
  const imageId = state.rounds[state.index];
  $("round-label").textContent = `Round ${state.index + 1} of ${state.rounds.length}`;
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
  const modelCorrect = answer.model_guess === answer.country;
  state.playerScore += playerCorrect ? 1 : 0;
  state.modelScore += modelCorrect ? 1 : 0;
  state.history.push({ country: answer.country, player: code, model: answer.model_guess });

  for (const button of document.querySelectorAll(".country")) {
    button.disabled = true;
    if (button.dataset.code === answer.country) button.classList.add("correct");
    else if (button.dataset.code === code) button.classList.add("wrong");
  }

  renderVerdict(answer, code, playerCorrect, modelCorrect);
  renderBars(answer.model_ranking, answer.country);
  $("heatmap").src = `/api/heatmaps/${state.model}/${imageId}.png`;
  $("place").textContent = [answer.place, countryName(answer.country)].filter(Boolean).join(", ");
  $("next-button").textContent = state.index + 1 < state.rounds.length ? "Next round →" : "See final result";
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
  const { playerScore, modelScore } = state;
  const outcome = playerScore > modelScore ? "You win!" : playerScore < modelScore ? "The model wins!" : "Draw!";
  $("final-score").textContent = `You ${playerScore} × ${modelScore} Model — ${outcome}`;
  const body = $("summary").querySelector("tbody");
  body.replaceChildren();
  state.history.forEach((round, i) => {
    const row = element("tr");
    row.append(element("td", null, String(i + 1)), element("td", null, countryName(round.country)));
    for (const guessCode of [round.player, round.model]) {
      const ok = guessCode === round.country;
      row.append(element("td", ok ? "ok" : "ko", `${ok ? "✔" : "✘"} ${countryName(guessCode)}`));
    }
    body.append(row);
  });
  show("end-screen");
}

// ---------- "Your photo" mode ----------

function setupPhotoMode() {
  const liveModels = state.config.models.filter((m) => m.live);
  const select = $("photo-model-select");
  for (const m of liveModels) {
    const option = element("option", null, `${m.name} — ${(m.val_accuracy * 100).toFixed(1)}% validation accuracy`);
    option.value = m.key;
    select.append(option);
  }
  $("photo-button").disabled = liveModels.length === 0;

  $("photo-button").addEventListener("click", () => {
    show("photo-screen");
    preloadModel();
  });
  $("photo-model-select").addEventListener("change", preloadModel);
  $("photo-back-button").addEventListener("click", () => show("start-screen"));
  $("photo-input").addEventListener("change", () => {
    const file = $("photo-input").files[0];
    $("photo-result").hidden = true;
    $("predict-button").disabled = !file;
    $("photo-preview-wrapper").hidden = !file;
    if (file) $("photo-preview").src = URL.createObjectURL(file);
  });
  $("predict-button").addEventListener("click", () => predictPhoto().catch((error) => {
    $("photo-status").textContent = `Error: ${error.message}`;
    $("predict-button").disabled = false;
  }));
}

// Load the selected model in the background while the player picks a photo.
const loadedModels = new Set();
async function preloadModel() {
  const key = $("photo-model-select").value;
  if (!key || loadedModels.has(key)) return;
  $("photo-status").textContent = "Loading the model in the background (can take up to a minute the first time)…";
  try {
    await api(`/api/load-model/${key}`, { method: "POST" });
    loadedModels.add(key);
    if ($("photo-model-select").value === key) $("photo-status").textContent = "Model ready.";
  } catch (error) {
    $("photo-status").textContent = `Error while loading the model: ${error.message}`;
  }
}

async function predictPhoto() {
  const form = new FormData();
  form.append("model", $("photo-model-select").value);
  form.append("file", $("photo-input").files[0]);
  $("predict-button").disabled = true;
  $("photo-result").hidden = true;
  $("photo-status").textContent = loadedModels.has($("photo-model-select").value)
    ? "Analyzing…"
    : "Analyzing… (waiting for the model to finish loading)";

  const response = await fetch("/api/predict", { method: "POST", body: form });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail ?? `HTTP ${response.status}`);

  const best = result.model_ranking[0];
  const verdict = $("photo-verdict");
  verdict.replaceChildren("Model's guess: ", element("strong", null, countryName(best.code)),
                          ` (${Math.round(best.probability * 100)}%)`);
  renderBars(result.model_ranking, null, "photo-bars");
  $("photo-heatmap").src = result.heatmap;
  $("photo-status").textContent = "";
  $("photo-result").hidden = false;
  $("predict-button").disabled = false;
  $("photo-result").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------- Rendering helpers ----------

function updateScore() {
  $("player-score").textContent = state.playerScore;
  $("model-score").textContent = state.modelScore;
}

function renderVerdict(answer, code, playerCorrect, modelCorrect) {
  const verdict = $("verdict");
  verdict.replaceChildren();
  verdict.append("Correct answer: ", element("strong", null, countryName(answer.country)));
  const line = element("span", "guesses");
  line.append(
    element("span", playerCorrect ? "ok" : "ko", `You: ${playerCorrect ? "✔" : "✘"} ${countryName(code)}`),
    element("span", modelCorrect ? "ok" : "ko", `Model: ${modelCorrect ? "✔" : "✘"} ${countryName(answer.model_guess)}`),
  );
  verdict.append(line);
}

function renderBars(ranking, trueCountry, containerId = "model-bars") {
  const container = $(containerId);
  container.replaceChildren();
  for (const { code, probability } of ranking) {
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
