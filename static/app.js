const byId = id => document.getElementById(id);
const form = byId("speech-form");
const filePicker = byId("audio-file");
const record = byId("record");
const playback = byId("playback");
const waveform = byId("waveform");
const analyze = byId("analyze");
const upload = byId("upload");
const status = byId("form-status");
const maxSeconds = 10;
let selectedAudio;
let audioUrl;
let peaks = [];
let recorder;
let recordingTimer;
let elapsedTimer;
let busy = false;

function showStatus(message, error = false) {
  status.textContent = message;
  status.dataset.error = error;
}

function setBusy(value) {
  busy = value;
  record.disabled = value;
  upload.disabled = value || recorder?.state === "recording";
  analyze.disabled = value || recorder?.state === "recording";
}

function drawWaveform() {
  const ratio = window.devicePixelRatio || 1;
  const width = waveform.clientWidth;
  const height = waveform.clientHeight;
  waveform.width = width * ratio;
  waveform.height = height * ratio;
  const context = waveform.getContext("2d");
  context.scale(ratio, ratio);
  context.strokeStyle = "#ced9f2";
  context.beginPath();
  context.moveTo(0, height / 2);
  context.lineTo(width, height / 2);
  context.stroke();
  context.fillStyle = "#4265d8";
  const spacing = width / (peaks.length || 1);
  peaks.forEach((peak, index) => {
    const size = Math.max(2, peak * height * .86);
    context.fillRect(index * spacing + 1, (height - size) / 2, Math.max(1, spacing - 2), size);
  });
}
new ResizeObserver(drawWaveform).observe(waveform);

function summarize(samples) {
  const bars = 96;
  const values = Array.from({ length: bars }, (_, bar) => {
    const start = Math.floor(bar * samples.length / bars);
    const end = Math.floor((bar + 1) * samples.length / bars);
    let max = 0;
    for (let index = start; index < end; index++) max = Math.max(max, Math.abs(samples[index]));
    return max;
  });
  const maximum = Math.max(.001, ...values);
  return values.map(value => value / maximum);
}

function toWave(buffer) {
  const length = Math.min(buffer.length, maxSeconds * buffer.sampleRate);
  const bytes = new ArrayBuffer(44 + 2 * length);
  const view = new DataView(bytes);
  const field = (offset, key) => [...key].forEach((letter, i) => view.setUint8(offset + i, letter.charCodeAt(0)));
  field(0, "RIFF");
  view.setUint32(4, bytes.byteLength - 8, true);
  field(8, "WAVE");
  field(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, buffer.sampleRate, true);
  view.setUint32(28, buffer.sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  field(36, "data");
  view.setUint32(40, length * 2, true);
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const mono = new Float32Array(length);
  for (let index = 0; index < length; index++) {
    for (const channel of channels) mono[index] += channel[index] / channels.length;
    const value = Math.max(-1, Math.min(1, mono[index]));
    view.setInt16(44 + index * 2, value < 0 ? value * 32768 : value * 32767, true);
  }
  return { blob: new Blob([bytes], { type: "audio/wav" }), peaks: summarize(mono) };
}

async function setClip(blob, filename, fromRecorder = false) {
  if (blob.size > 32 * 1024 * 1024) {
    showStatus("Choose an audio file smaller than 32 MB.", true);
    return;
  }
  setBusy(true);
  showStatus("Preparing audio…");
  let context;
  let clip = blob;
  let duration = null;
  peaks = [];
  try {
    context = new AudioContext();
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const wave = toWave(decoded);
    clip = wave.blob;
    peaks = wave.peaks;
    duration = decoded.duration;
  } catch {
    if (fromRecorder) {
      showStatus("Could not read this recording. Try uploading an audio file.", true);
      setBusy(false);
      return;
    }
  } finally {
    if (context) await context.close().catch(() => {});
  }
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  selectedAudio = clip;
  audioUrl = URL.createObjectURL(clip);
  playback.src = audioUrl;
  playback.hidden = false;
  byId("clip-name").textContent = filename;
  byId("clip-time").textContent = duration === null ? "—" : `${Math.min(duration, maxSeconds).toFixed(1)} s`;
  byId("result").hidden = true;
  byId("empty-result").hidden = false;
  drawWaveform();
  showStatus(duration > maxSeconds ? "Using the first 10 seconds. Enter the transcript for that segment." : "");
  setBusy(false);
}

upload.addEventListener("click", () => filePicker.click());
filePicker.addEventListener("change", () => {
  const file = filePicker.files[0];
  filePicker.value = "";
  if (file) void setClip(file, file.name);
});

record.addEventListener("click", async () => {
  if (recorder?.state === "recording") {
    recorder.stop();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    showStatus("Microphone recording is unavailable here. You can upload a clip.", true);
    return;
  }
  setBusy(true);
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream);
    const chunks = [];
    recorder.addEventListener("dataavailable", event => chunks.push(event.data));
    recorder.addEventListener("stop", () => {
      clearTimeout(recordingTimer);
      clearInterval(elapsedTimer);
      stream.getTracks().forEach(track => track.stop());
      record.dataset.recording = "false";
      record.lastElementChild.textContent = "Record";
      const blob = new Blob(chunks, { type: recorder.mimeType });
      recorder = null;
      void setClip(blob, "Microphone recording", true);
    }, { once: true });
    recorder.start();
    const started = performance.now();
    record.dataset.recording = "true";
    record.lastElementChild.textContent = "Stop recording";
    byId("clip-time").textContent = "0.0 s";
    elapsedTimer = setInterval(() => {
      byId("clip-time").textContent = `${Math.min((performance.now() - started) / 1000, maxSeconds).toFixed(1)} s`;
    }, 100);
    recordingTimer = setTimeout(() => {
      if (recorder?.state === "recording") recorder.stop();
    }, maxSeconds * 1000);
    showStatus("Recording…");
  } catch {
    stream?.getTracks().forEach(track => track.stop());
    recorder = null;
    showStatus("Could not access the microphone. Check browser permissions or upload a clip.", true);
  } finally {
    setBusy(false);
  }
});

function showResult(data) {
  byId("emotion").textContent = data.emotion;
  byId("top-score").textContent = `${(data.scores[0].score * 100).toFixed(1)}% model score`;
  const scores = data.scores.map(({ label, score }) => {
    const row = document.createElement("div");
    row.className = "reading";
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("div");
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("i");
    fill.style.width = `${score * 100}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.textContent = `${(score * 100).toFixed(1)}%`;
    row.append(name, track, value);
    return row;
  });
  byId("emotion-scores").replaceChildren(...scores);
  const ratings = ["valence", "arousal", "dominance"].map(name => {
    const value = data.vad[name];
    const tile = document.createElement("div");
    tile.className = "rating";
    const label = document.createElement("span");
    label.textContent = name;
    const number = document.createElement("strong");
    number.textContent = value.toFixed(2);
    tile.append(label, number);
    return tile;
  });
  byId("ratings").replaceChildren(...ratings);
  byId("indicator").textContent = data.indicator;
  byId("empty-result").hidden = true;
  byId("result").hidden = false;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || recorder?.state === "recording") return;
  if (!selectedAudio) {
    showStatus("Record or upload a clip before analyzing.", true);
    return;
  }
  const transcript = byId("transcript").value.trim();
  if (!transcript) {
    showStatus("Enter the transcript for this clip.", true);
    return;
  }
  const input = new FormData();
  input.append("audio", selectedAudio, selectedAudio.name || "clip.wav");
  input.append("transcript", transcript);
  setBusy(true);
  showStatus("Analyzing speech… The first prediction may take longer while the model loads.");
  try {
    const response = await fetch("/api/predict", { method: "POST", body: input });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not analyze speech.");
    showResult(data);
    showStatus("Analysis complete.");
  } catch (error) {
    showStatus(error.message || "Could not reach the local server.", true);
  } finally {
    setBusy(false);
  }
});

fetch("/api/health").then(response => response.json()).then(data => {
  const connection = byId("connection");
  connection.dataset.status = data.ready ? "ready" : "error";
  connection.lastElementChild.textContent = data.ready ? "Model files ready" : "Model files missing";
  if (!data.ready) showStatus(`Missing model files: ${data.missing.join(", ")}.`, true);
}).catch(() => {
  const connection = byId("connection");
  connection.dataset.status = "error";
  connection.lastElementChild.textContent = "Server unavailable";
});
