"use strict";

const $ = (id) => document.getElementById(id);
const DEMO_RHYTHM = `tempo: 100
meter: 4/4
sequence:
  - ipa: "tʰa"
    beat: 0
    duration_beats: 1
    label: "aspirated"
  - ipa: "ta"
    beat: 1
    duration_beats: 1
    label: "unaspirated"
  - ipa: "ɾa"
    beat: 2
    duration_beats: 1
    label: "tap"
  - ipa: "ʔa"
    beat: 3
    duration_beats: 1
    label: "glottalized"`;

let current = null;
let eventInputs = [];

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || response.statusText);
  }
  return data;
}

function post(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function settingsPayload() {
  return {
    sample_rate: parseInt($("sample-rate").value, 10),
    base_f0: parseFloat($("base-f0").value),
    coarticulation: $("coarticulation").value,
    normalize: $("normalize").checked,
    level_scale: parseFloat($("level-scale").value),
  };
}

function showError(error) {
  $("warnings").textContent = `Error: ${error.message}`;
}

function latestAudioName(data) {
  const names = Object.keys(data.audio_urls);
  const resynths = names.filter((name) => name.startsWith("resynth_"));
  if (resynths.length === 0) {
    return "phrase";
  }
  return resynths.sort((a, b) => parseInt(a.split("_")[1], 10) - parseInt(b.split("_")[1], 10)).pop();
}

function renderProject(data) {
  current = data;
  $("warnings").textContent = data.warnings.length ? data.warnings.join("\n") : "";
  $("provenance-legend").textContent = Object.entries(data.provenance)
    .map(([field, provenance]) => `${field}: ${provenance}`)
    .join(" · ");
  const annotations = data.annotations;
  $("frame-info").textContent =
    `${annotations.n_frames} frames · hop ${annotations.hop} samples · ` +
    `method ${annotations.method} v${annotations.method_version} · ` +
    `energy unit: ${annotations.energy_unit}`;
  $("edit-log").textContent = data.edits.length
    ? `${data.edits.length} edit(s) logged; original annotations preserved`
    : "no annotation edits yet";
  $("regenerate").disabled = false;
  $("resynthesize").disabled = false;
  $("undo").disabled = data.edits.length === 0;
  $("save-project").disabled = false;
  $("export-json").href = `/api/project/${data.id}/export_annotations`;
  $("export-csv").href = `/api/project/${data.id}/export_csv`;
  const audioName = latestAudioName(data);
  $("wav-link").href = data.audio_urls[audioName];
  const player = $("player");
  player.src = data.audio_urls[audioName];
  player.load();
  buildEventsTable(data);
  drawAll(data);
}

function buildEventsTable(data) {
  const tbody = document.querySelector("#events-table tbody");
  tbody.replaceChildren();
  eventInputs = [];
  for (const event of data.events) {
    const row = document.createElement("tr");
    const values = [event.index + 1, event.ipa || "(rest)", event.label || "", event.onset.toFixed(3), event.duration.toFixed(3)];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    }
    const inputs = {};
    for (const field of ["periodic", "aperiodic", "f0"]) {
      const cell = document.createElement("td");
      const input = document.createElement("input");
      input.type = "number";
      input.step = "0.1";
      input.min = "0";
      input.value = "1";
      input.title = `${field} gain for event ${event.index + 1}`;
      cell.appendChild(input);
      row.appendChild(cell);
      inputs[field] = input;
    }
    const playCell = document.createElement("td");
    const playButton = document.createElement("button");
    playButton.type = "button";
    playButton.textContent = "Play";
    playButton.addEventListener("click", () => {
      $("loop-start").value = event.onset.toFixed(3);
      $("loop-end").value = (event.onset + event.duration).toFixed(3);
      $("loop-enabled").checked = true;
      const player = $("player");
      player.currentTime = event.onset;
      player.play();
    });
    playCell.appendChild(playButton);
    row.appendChild(playCell);
    tbody.appendChild(row);
    eventInputs.push({ event, inputs });
  }
}

function canvasContext(id) {
  const canvas = $(id);
  canvas.width = canvas.clientWidth || 600;
  return canvas.getContext("2d");
}

function drawBoundaries(ctx, data, width, height) {
  const duration = data.duration || 1;
  const x = (time) => (time / duration) * width;
  ctx.save();
  ctx.strokeStyle = "rgba(36, 52, 77, 0.35)";
  ctx.lineWidth = 1;
  for (const bar of data.grid.bars) {
    ctx.beginPath();
    ctx.moveTo(x(bar), 0);
    ctx.lineTo(x(bar), height);
    ctx.stroke();
  }
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = "rgba(36, 52, 77, 0.18)";
  for (const beat of data.grid.beats) {
    ctx.beginPath();
    ctx.moveTo(x(beat), 0);
    ctx.lineTo(x(beat), height);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const phone of data.phones) {
    ctx.strokeStyle = phone.supported ? "rgba(160, 90, 0, 0.45)" : "rgba(200, 0, 0, 0.6)";
    ctx.beginPath();
    ctx.moveTo(x(phone.start), 0);
    ctx.lineTo(x(phone.start), height);
    ctx.stroke();
  }
  ctx.restore();
}

function drawWaveform(data) {
  const ctx = canvasContext("waveform");
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  ctx.clearRect(0, 0, width, height);
  const peaks = data.waveform.peaks;
  if (!peaks.length) {
    return;
  }
  const middle = height / 2;
  ctx.fillStyle = "#24344d";
  ctx.beginPath();
  peaks.forEach((peak, index) => {
    const x = (index / peaks.length) * width;
    const y = middle - peak * middle * 0.95;
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  for (let index = peaks.length - 1; index >= 0; index -= 1) {
    const x = (index / peaks.length) * width;
    const y = middle + peaks[index] * middle * 0.95;
    ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fill();
  drawBoundaries(ctx, data, width, height);
}

function drawSpectrogram(data) {
  const ctx = canvasContext("spectrogram");
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  ctx.clearRect(0, 0, width, height);
  const spec = data.spectrogram;
  if (!spec.width || !spec.height) {
    return;
  }
  const bytes = Uint8Array.from(atob(spec.data), (char) => char.charCodeAt(0));
  const offscreen = document.createElement("canvas");
  offscreen.width = spec.width;
  offscreen.height = spec.height;
  const offCtx = offscreen.getContext("2d");
  const image = offCtx.createImageData(spec.width, spec.height);
  for (let row = 0; row < spec.height; row += 1) {
    const sourceRow = spec.height - 1 - row;
    for (let column = 0; column < spec.width; column += 1) {
      const value = bytes[sourceRow * spec.width + column];
      const target = (row * spec.width + column) * 4;
      image.data[target] = value;
      image.data[target + 1] = value;
      image.data[target + 2] = value;
      image.data[target + 3] = 255;
    }
  }
  offCtx.putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offscreen, 0, 0, width, height);
  drawBoundaries(ctx, data, width, height);
}

function annotationArrays(data) {
  const annotations = data.annotations;
  return {
    time: annotations.time,
    f0: annotations.f0,
    voiced: annotations.voiced,
    voicing: annotations.voicing_prob,
    periodic: annotations.periodic_power,
    aperiodic: annotations.aperiodic_power,
    total: annotations.total_power,
  };
}

function drawF0(data) {
  const ctx = canvasContext("f0-track");
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  ctx.clearRect(0, 0, width, height);
  const arrays = annotationArrays(data);
  const duration = data.duration || 1;
  const maxF0 = Math.max(300, ...arrays.f0) * 1.1;
  const x = (time) => (time / duration) * width;
  ctx.fillStyle = "rgba(90, 140, 200, 0.25)";
  arrays.time.forEach((time, index) => {
    const barHeight = arrays.voicing[index] * height;
    ctx.fillRect(x(time), height - barHeight, Math.max(1, width / arrays.time.length), barHeight);
  });
  ctx.strokeStyle = "#24344d";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let started = false;
  arrays.time.forEach((time, index) => {
    if (!arrays.voiced[index] || arrays.f0[index] <= 0) {
      started = false;
      return;
    }
    const px = x(time);
    const py = height - (arrays.f0[index] / maxF0) * height;
    if (!started) {
      ctx.moveTo(px, py);
      started = true;
    } else {
      ctx.lineTo(px, py);
    }
  });
  ctx.stroke();
  ctx.fillStyle = "#5c6b7a";
  ctx.font = "10px sans-serif";
  ctx.fillText(`0–${maxF0.toFixed(0)} Hz`, 4, 12);
  drawBoundaries(ctx, data, width, height);
}

function drawPowers(data) {
  const ctx = canvasContext("power-tracks");
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  ctx.clearRect(0, 0, width, height);
  const arrays = annotationArrays(data);
  const duration = data.duration || 1;
  const toDb = (value) => 10 * Math.log10(Math.max(value, 1e-12));
  let maxDb = -120;
  for (const value of arrays.total) {
    maxDb = Math.max(maxDb, toDb(value));
  }
  const minDb = maxDb - 60;
  const x = (time) => (time / duration) * width;
  const y = (db) => height - ((db - minDb) / (maxDb - minDb)) * height;
  const tracks = [
    { values: arrays.total, color: "#8a97a5" },
    { values: arrays.periodic, color: "#2563eb" },
    { values: arrays.aperiodic, color: "#ea7317" },
  ];
  for (const track of tracks) {
    ctx.strokeStyle = track.color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    track.values.forEach((value, index) => {
      const px = x(arrays.time[index]);
      const py = y(Math.max(toDb(value), minDb));
      if (index === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    });
    ctx.stroke();
  }
  ctx.fillStyle = "#5c6b7a";
  ctx.font = "10px sans-serif";
  ctx.fillText(`gray: total · blue: periodic · orange: aperiodic (${minDb.toFixed(0)}…${maxDb.toFixed(0)} dB)`, 4, 12);
  drawBoundaries(ctx, data, width, height);
}

function drawAll(data) {
  drawWaveform(data);
  drawSpectrogram(data);
  drawF0(data);
  drawPowers(data);
}

async function generate() {
  try {
    const data = await post("/api/generate", {
      ipa_text: $("ipa-text").value,
      rhythm_text: $("rhythm-text").value,
      ...settingsPayload(),
    });
    renderProject(data);
  } catch (error) {
    showError(error);
  }
}

async function regenerate() {
  if (!current) {
    return;
  }
  try {
    const data = await post(`/api/project/${current.id}/regenerate`, {
      ipa_text: $("ipa-text").value,
      rhythm_text: $("rhythm-text").value,
      ...settingsPayload(),
    });
    renderProject(data);
  } catch (error) {
    showError(error);
  }
}

async function resynthesize() {
  if (!current) {
    return;
  }
  const edits = [];
  for (const { event, inputs } of eventInputs) {
    const start = event.onset;
    const end = event.onset + event.duration;
    const periodic = parseFloat(inputs.periodic.value);
    const aperiodic = parseFloat(inputs.aperiodic.value);
    const f0 = parseFloat(inputs.f0.value);
    if (periodic !== 1) {
      edits.push({ start_time: start, end_time: end, field: "periodic_power", mode: "multiply", value: periodic });
    }
    if (aperiodic !== 1) {
      edits.push({ start_time: start, end_time: end, field: "aperiodic_power", mode: "multiply", value: aperiodic });
    }
    if (f0 !== 1) {
      edits.push({ start_time: start, end_time: end, field: "f0", mode: "multiply", value: f0 });
    }
  }
  if (edits.length === 0) {
    showError(new Error("Set at least one gain to a value different from 1"));
    return;
  }
  try {
    const data = await post(`/api/project/${current.id}/resynthesize`, {
      edits,
      normalize: $("normalize").checked,
    });
    renderProject(data);
  } catch (error) {
    showError(error);
  }
}

async function undo() {
  if (!current) {
    return;
  }
  try {
    const data = await post(`/api/project/${current.id}/undo`, {});
    renderProject(data);
  } catch (error) {
    showError(error);
  }
}

async function saveProject() {
  if (!current) {
    return;
  }
  try {
    const data = await post(`/api/project/${current.id}/save`, { directory: $("save-directory").value });
    $("project-message").textContent = `Saved project: ${data.saved}`;
  } catch (error) {
    showError(error);
  }
}

async function loadProject() {
  try {
    const data = await post("/api/project/load", { directory: $("load-directory").value });
    $("project-message").textContent = `Loaded project from ${$("load-directory").value}`;
    renderProject(data);
  } catch (error) {
    showError(error);
  }
}

function enforceLoop() {
  const player = $("player");
  if (!$("loop-enabled").checked) {
    return;
  }
  const start = parseFloat($("loop-start").value) || 0;
  const end = parseFloat($("loop-end").value) || player.duration;
  if (player.currentTime >= end) {
    player.currentTime = start;
  }
}

$("generate").addEventListener("click", generate);
$("regenerate").addEventListener("click", regenerate);
$("resynthesize").addEventListener("click", resynthesize);
$("undo").addEventListener("click", undo);
$("save-project").addEventListener("click", saveProject);
$("load-project").addEventListener("click", loadProject);
$("load-example").addEventListener("click", () => {
  $("rhythm-text").value = DEMO_RHYTHM;
  $("ipa-text").value = "";
});
$("level-scale").addEventListener("input", () => {
  $("level-scale-value").textContent = parseFloat($("level-scale").value).toFixed(2);
});
$("player").addEventListener("timeupdate", enforceLoop);
window.addEventListener("resize", () => {
  if (current) {
    drawAll(current);
  }
});

api("/api/status")
  .then((status) => {
    $("status").textContent =
      `ipa_rhythm_lab ${status.version} · backend ${status.backend.id} v${status.backend.version} · ` +
      `analysis ${status.analysis_method} v${status.analysis_version} · local only, no cloud inference`;
  })
  .catch((error) => {
    $("status").textContent = `status unavailable: ${error.message}`;
  });
