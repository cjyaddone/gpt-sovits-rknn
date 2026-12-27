"use strict";

const $ = (id) => document.getElementById(id);
const stages = [
  ["front_ms", "Frontend"], ["s1_ms", "S1"], ["s2_ms", "S2"], ["dit_ms", "DiT"], ["vocoder_ms", "Vocoder"],
];
const statusLabels = { idle: "Idle", queued: "Queued", running: "Generating", done: "Complete", error: "Failed" };
const dayTime = new Intl.DateTimeFormat("en-US", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
const number = new Intl.NumberFormat("en-US");
let voiceNames = { ri05: "Ri05", jsut: "JSUT" };
const presetIds = new Set(["ri05", "jsut", "stream"]);

function updateModelLabel() {
  const streaming = voice.value === "stream";
  $("add-reference").hidden = streaming;
  $("model").textContent = streaming ? "Autoregressive S1 · 22-layer DiT · Streaming playback" : "Masked S1 · 11-layer DiT · 2 steps · Japanese only";
}
let period = "24h";
let boardState = "loading";
let current = null;
let pending = localStorage.getItem("v5turbo-pending");
let submitting = false;
let layoutAudio = null;
let voiceRevision = 0;

const text = $("text");
const language = $("language");
const examples = {
  ja: "朝の船に乗るため、まだ店が開いていない通りを港へ向かいました。",
  zh: "早上好，今天的天气很适合出去走走。",
  yue: "早晨，今日天氣好好，一齊出去行吓啦！",
  ko: "안녕하세요. 오늘은 산책하기 좋은 날이에요.",
  en: "Good morning! Let's take a walk by the river.",
  auto: "早上好。Good morning! 今日はいい天気ですね。",
  auto_yue: "大家好，Welcome to Hong Kong!"
};
function updateLanguage() {
  const code = language.value.replace(/^all_/, "");
  text.lang = code.startsWith("auto") ? "" : code;
  text.placeholder = examples[code];
}
language.addEventListener("change", () => {
  localStorage.setItem("v5turbo-language", language.value);
  updateLanguage();
});
let languageKey;
function updateLanguages(available, defaultLanguage) {
  const key = JSON.stringify(available);
  if (key === languageKey) return;
  languageKey = key;
  const preferred = localStorage.getItem("v5turbo-language") || defaultLanguage;
  language.replaceChildren(...Object.entries(available).map(([id, name]) => new Option(name, id)));
  language.value = Object.hasOwn(available, preferred) ? preferred : defaultLanguage;
  language.disabled = language.length === 1;
  updateLanguage();
}
const player = $("player");
const voice = $("voice");
const referenceDialog = $("reference-dialog");
let live = null;

function stopPlayback() {
  if (!live) return;
  live.abort.abort();
  live.context.close();
  live = null;
  $("live").hidden = true;
}

function startPlayback() {
  const context = new AudioContext({ latencyHint: "interactive" });
  const stream = { context, abort: new AbortController(), start: performance.now(), next: 0, gaps: 0 };
  live = stream;
  $("live").hidden = false;
  $("live-note").textContent = "Waiting for the first audio chunk…";
  stream.ready = context.resume();
  return stream;
}

function scheduleAudio(stream, bytes) {
  const ctx = stream.context;
  const buffer = ctx.createBuffer(1, bytes.length / 2, 48000);
  const samples = buffer.getChannelData(0);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  const now = ctx.currentTime;
  if (stream.next === 0) {
    const startupMs = 50;
    stream.next = now + startupMs / 1000;
    stream.firstMs = performance.now() - stream.start + startupMs;
  } else if (stream.next < now) {
    stream.gaps++;
    stream.next = now + 0.03;
  }
  source.start(stream.next);
  stream.next += buffer.duration;
  stream.last = source;
  source.onended = () => {
    if (live === stream && stream.done && stream.last === source) stopPlayback();
  };
  $("live-note").textContent = `Streaming · Playback started in ${duration(stream.firstMs)}`;
}

async function followStream(stream, id) {
  try {
    const response = await fetch(`/api/jobs/${id}/stream`, { signal: stream.abort.signal });
    if (!response.ok || !response.body) throw new Error();
    await stream.ready;
    const reader = response.body.getReader();
    let pendingBytes = new Uint8Array();
    while (live === stream) {
      const { done, value } = await reader.read();
      if (live !== stream) return;
      if (done) break;
      const bytes = new Uint8Array(pendingBytes.length + value.length);
      bytes.set(pendingBytes);
      bytes.set(value, pendingBytes.length);
      const count = bytes.length - bytes.length % 2;
      if (count >= 7680) {
        scheduleAudio(stream, bytes.subarray(0, count));
        pendingBytes = bytes.slice(count);
      } else {
        pendingBytes = bytes;
      }
    }
    if (pendingBytes.length % 2) throw new Error();
    if (pendingBytes.length) scheduleAudio(stream, pendingBytes);
    stream.done = true;
    if (stream.next <= stream.context.currentTime) stopPlayback();
  } catch {
    if (live !== stream) return;
    stopPlayback();
    $("form-message").textContent = "Streaming stopped. The full WAV will be available when synthesis finishes.";
    $("form-message").hidden = false;
  }
}

$("stop-live").addEventListener("click", stopPlayback);
player.addEventListener("play", stopPlayback);

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function duration(ms) {
  if (ms == null) return "—";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

async function request(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error || "The device is temporarily unavailable.");
    error.status = response.status;
    throw error;
  }
  return body;
}

function refreshButton() {
  $("generate").disabled = boardState !== "ready" || submitting || Boolean(pending) || !text.value.trim();
}

function updateCount() {
  $("count").textContent = `${Array.from(text.value).length} / ${text.maxLength}`;
  refreshButton();
}

function setPending(id) {
  pending = id;
  if (id) localStorage.setItem("v5turbo-pending", id);
  else localStorage.removeItem("v5turbo-pending");
  refreshButton();
}

function updateVoices(newVoices, selected) {
  const preferred = selected || localStorage.getItem("v5turbo-voice") || voice.value;
  if (Object.keys(newVoices).length !== Object.keys(voiceNames).length ||
      Object.keys(newVoices).some((id) => voiceNames[id] !== newVoices[id])) {
    const presets = element("optgroup");
    presets.label = "Presets";
    const uploads = element("optgroup");
    uploads.label = "Custom voices";
    for (const [id, label] of Object.entries(newVoices)) {
      const option = element("option", label);
      option.value = id;
      (presetIds.has(id) ? presets : uploads).append(option);
    }
    voice.replaceChildren(presets);
    if (uploads.childElementCount) voice.append(uploads);
  }
  voiceNames = newVoices;
  voice.value = Object.hasOwn(newVoices, preferred) ? preferred : Object.keys(newVoices)[0];
  updateModelLabel();
}

function statusTag(status) {
  const tag = element("span", statusLabels[status] || status, "state-label");
  tag.dataset.status = status;
  return tag;
}

function display(job) {
  if (live && (live.id !== job.id || job.status === "error")) stopPlayback();
  current = job.id;
  $("result-state").textContent = statusLabels[job.status];
  $("result-state").dataset.status = job.status;
  $("result-ready").hidden = job.status !== "done";
  $("result-empty").hidden = job.status === "done";
  $("result-empty").dataset.working = String(["queued", "running"].includes(job.status));
  if (job.status !== "done") {
    if (layoutAudio) player.pause();
    $("result-note").textContent = job.error || (job.status === "queued" ? "Waiting in the queue." : "Generating audio…");
    return;
  }
  if (layoutAudio !== job.id) {
    player.src = job.audio_url;
    layoutAudio = job.id;
  }
  $("download").href = `${job.audio_url}?download=1`;
  const metrics = job.metrics;
  $("result-metrics").replaceChildren(...[
    ["Request time", duration(job.wall_ms)], ["Audio length", duration(metrics.duration_s * 1000)], ["RTF", metrics.rtf.toFixed(3)],
  ].map(([label, value]) => {
    const item = element("div");
    item.append(element("strong", value), element("span", label));
    return item;
  }));
  const details = stages.map(([key, name]) => element("span", `${name} ${duration(metrics[key])}`));
  if (metrics.first_pcm_ms != null) details.unshift(element("span", `First PCM ${duration(metrics.first_pcm_ms)}`));
  if (metrics.reference_ms >= 1) details.unshift(element("span", `Reference ${duration(metrics.reference_ms)}`));
  $("result-stages").replaceChildren(...details, element("span", `Queue ${duration(job.queue_ms)}`), element("span", `Seed ${job.seed}`));
}

async function pollJob(id) {
  if (pending !== id) return;
  try {
    const job = await request(`/api/jobs/${id}`);
    if (current === id || current === null) display(job);
    if (job.status === "done" || job.status === "error") {
      setPending(null);
      refreshStats();
      refreshStatus();
      return;
    }
  } catch (error) {
    if (error.status === 404) {
      setPending(null);
      display({ id, status: "error", error: "Previous request not found." });
      return;
    }
  }
  setTimeout(() => pollJob(id), 750);
}

async function refreshStatus() {
  let label;
  const revision = voiceRevision;
  try {
    const status = await request("/api/status");
    boardState = status.state;
    if (revision === voiceRevision) updateVoices(status.voices);
    updateLanguages(status.languages, status.default_language);
    text.maxLength = status.max_chars;
    label = { loading: "Loading model", unavailable: "Model unavailable", ready: "Device ready" }[boardState] || "Connecting";
    if (boardState === "ready" && (status.running || status.queued)) {
      label = status.queued ? `Busy · ${status.queued} queued` : "Generating";
    }
  } catch {
    boardState = "offline";
    label = "Offline";
  }
  $("health").dataset.state = boardState;
  $("health-text").textContent = label;
  updateCount();
}

function displayStages(values) {
  const total = Object.values(values).reduce((sum, value) => sum + value, 0);
  $("stage-total").textContent = total ? `${duration(total)} per request` : "";
  $("stage-track").replaceChildren();
  $("stage-legend").replaceChildren();
  for (const [index, [key, label]] of stages.entries()) {
    const value = values[key];
    const bar = element("span");
    bar.dataset.stage = index;
    bar.style.width = `${total ? value / total * 100 : 0}%`;
    const legend = element("div", null, "stage-key");
    const dot = element("i");
    dot.dataset.stage = index;
    legend.append(dot, element("span", `${label} ${duration(value)}`));
    $("stage-track").append(bar);
    $("stage-legend").append(legend);
  }
}

function displayHistory(rows) {
  const body = $("history");
  body.replaceChildren();
  $("empty-history").hidden = Boolean(rows.length);
  for (const job of rows) {
    const row = element("tr");
    row.append(element("td", dayTime.format(job.created_at * 1000)), element("td", job.text),
      element("td", `${voiceNames[job.voice] || job.voice} · ${job.language}`));
    const status = element("td");
    status.append(statusTag(job.status));
    row.append(status, element("td", duration(job.metrics?.total_ms)),
      element("td", job.metrics ? job.metrics.rtf.toFixed(3) : "—"));
    const action = element("td");
    if (job.status === "done" || job.status === "error") {
      const button = element("button", job.status === "done" ? "Play" : "View", "text-button");
      button.type = "button";
      button.addEventListener("click", () => {
        display(job);
        $("result-title").scrollIntoView({ block: "nearest" });
      });
      action.append(button);
    }
    row.append(action);
    body.append(row);
  }
}

async function refreshStats() {
  const selected = period;
  try {
    const metrics = await request(`/api/stats?period=${selected}`);
    if (selected !== period) return;
    $("total").textContent = number.format(metrics.total);
    $("total-note").textContent = `${number.format(metrics.completed)} completed · ${number.format(metrics.failed)} failed`;
    $("success-rate").textContent = metrics.success_rate == null ? "—" : `${(100 * metrics.success_rate).toFixed(1)}%`;
    $("success-note").textContent = "Finished requests";
    $("p50").textContent = duration(metrics.p50_ms);
    $("p95").textContent = `P95 · ${duration(metrics.p95_ms)}`;
    $("rtf").textContent = metrics.average_rtf == null ? "—" : metrics.average_rtf.toFixed(3);
    $("audio-seconds").textContent = `Total audio · ${duration(metrics.audio_seconds * 1000)}`;
    displayStages(metrics.stages);
    displayHistory(metrics.recent);
  } catch {
    $("total-note").textContent = "Stats unavailable";
  }
}

$("synthesis").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting || pending) return;
  submitting = true;
  refreshButton();
  $("form-message").hidden = true;
  $("form-message").dataset.kind = "error";
  try {
    stopPlayback();
    player.pause();
    const stream = voice.value === "stream" && window.AudioContext ? startPlayback() : null;
    const seed = $("seed").value;
    const job = await request("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text.value, language: language.value, voice: voice.value, seed: seed ? Number(seed) : null }) });
    setPending(job.id);
    if (stream && stream === live) {
      stream.id = job.id;
      followStream(stream, job.id);
    }
    display(job);
    pollJob(job.id);
    refreshStats();
  } catch (error) {
    stopPlayback();
    $("form-message").textContent = error.message;
    $("form-message").hidden = false;
  } finally {
    submitting = false;
    refreshButton();
  }
});

voice.addEventListener("change", () => {
  localStorage.setItem("v5turbo-voice", voice.value);
  updateModelLabel();
});
$("add-reference").addEventListener("click", () => referenceDialog.showModal());
$("close-reference").addEventListener("click", () => referenceDialog.close());
$("reference-upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("upload-reference");
  if (button.disabled) return;
  const message = $("reference-message");
  message.hidden = true;
  button.disabled = true;
  button.textContent = "Uploading…";
  try {
    const form = new FormData(event.currentTarget);
    if (!form.get("name").trim()) form.set("name", form.get("audio").name.replace(/\.[^.]+$/, ""));
    const saved = await request("/api/references", { method: "POST", body: form });
    localStorage.setItem("v5turbo-voice", saved.id);
    voiceRevision += 1;
    updateVoices({ ...voiceNames, [saved.id]: saved.name }, saved.id);
    event.target.reset();
    referenceDialog.close();
    $("form-message").textContent = `Selected ${saved.name} (${saved.duration_s.toFixed(2)} s).`;
    $("form-message").dataset.kind = "success";
    $("form-message").hidden = false;
  } catch (error) {
    message.textContent = error.message;
    message.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Upload and select";
  }
});

$("example").addEventListener("click", () => {
  text.value = text.placeholder;
  text.focus();
  updateCount();
});
text.addEventListener("input", updateCount);
for (const button of document.querySelectorAll("[data-period]")) {
  button.addEventListener("click", () => {
    period = button.dataset.period;
    for (const item of document.querySelectorAll("[data-period]")) item.setAttribute("aria-pressed", String(item === button));
    $("csv").href = `/api/stats.csv?period=${period}`;
    refreshStats();
  });
}
updateCount();
refreshStatus();
refreshStats();
if (pending) pollJob(pending);
setInterval(refreshStatus, 2500);
setInterval(refreshStats, 6000);
