// The goonnx browser demo. All model work happens in worker.js; this file
// draws the page. Text from visitors' models is always set with
// textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const MAX_MODEL_BYTES = 150 * 1024 * 1024;

// Counters the browser tests read.
const stats = { digitSent: 0, digitInFlight: 0, maxDigitInFlight: 0, digitAnswered: 0 };
window.goonnxDemo = { stats };

// ---------------------------------------------------------------- workers

// Two copies of the Go program run in separate workers, so a long run of
// the visitor's model never holds up digits and text:
//   main  reads digits and text;
//   lab   inspects and runs the visitor's own model, and is the one that
//         Stop and running out of memory restart.
// The page downloads the program once and gives each worker a copy.

// The smallest module using a SIMD instruction: valid only where
// WebAssembly SIMD is supported.
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

let programPromise = null;
function program() {
  if (!programPromise) {
    programPromise = loadProgram().catch((e) => {
      programPromise = null; // try the download again next time
      throw e;
    });
  }
  return programPromise;
}

async function loadProgram() {
  const res = await fetch(WebAssembly.validate(SIMD_PROBE) ? "goonnx-simd.bin" : "goonnx.bin");
  if (!res.ok) throw new Error(`The program could not be downloaded (${res.status}).`);
  let bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
}

// goWorker runs one copy of the program. onReady runs after every start;
// onFail when it cannot start; onCrash when it ends on its own after
// starting (the caller decides whether to restart it).
function goWorker({ onReady, onFail, onCrash, onProgress, onPiece }) {
  const w = { worker: null, ready: false, pending: new Map(), nextId: 0, timer: 0 };

  function rejectAll(message) {
    for (const p of w.pending.values()) p.reject(new Error(message));
    w.pending = new Map();
  }

  function end(message, crashed) {
    if (!w.worker) return;
    console.warn("goonnx worker ended:", message);
    clearTimeout(w.timer);
    w.worker.terminate();
    w.worker = null;
    const wasReady = w.ready;
    w.ready = false;
    rejectAll(crashed ? "The demo restarted." : message);
    if (!crashed) return;
    if (wasReady) onCrash();
    else onFail();
  }

  w.start = async () => {
    if (w.worker) return;
    const worker = new Worker("worker.js");
    w.worker = worker;
    w.ready = false;
    worker.onmessage = (e) => {
      const m = e.data;
      if (w.worker !== worker) return;
      if (m.type === "ready") {
        clearTimeout(w.timer);
        w.ready = true;
        onReady(m);
      } else if (m.type === "progress") {
        if (onProgress) onProgress(m);
      } else if (m.type === "piece") {
        if (onPiece) onPiece(m);
      } else if (m.type === "result" || m.type === "error") {
        const p = w.pending.get(m.id);
        if (!p) return;
        w.pending.delete(m.id);
        if (m.type === "result") p.resolve(m.value);
        else p.reject(new Error(m.message));
      } else if (m.type === "stopped") {
        end(m.message, true);
      }
    };
    worker.onerror = () => end("The worker failed.", true);
    clearTimeout(w.timer);
    w.timer = setTimeout(() => {
      if (w.worker === worker && !w.ready) end("The program took too long to start.", true);
    }, 60000);
    try {
      const bytes = await program();
      if (w.worker === worker) worker.postMessage({ type: "start", program: bytes.slice(0) });
    } catch (e) {
      if (w.worker === worker) end(e.message, true);
    }
  };

  // stop ends the worker at once; pending requests fail with message.
  w.stop = (message) => end(message, false);

  // post sends a message outside the request queue, such as a chat cancel.
  w.post = (msg) => {
    if (w.worker) w.worker.postMessage(msg);
  };

  w.call = (op, args, transfer) => {
    if (!w.worker) return Promise.reject(new Error("The demo is restarting."));
    const id = ++w.nextId;
    return new Promise((resolve, reject) => {
      w.pending.set(id, { resolve, reject });
      w.worker.postMessage({ id, op, args }, transfer || []);
    });
  };
  return w;
}

let textWanted = false; // the visitor loaded the text model
let ownBytes = null; // the visitor's model, kept across restarts

function showRestarted() {
  const n = $("restarted");
  n.textContent = "That was too big for this browser tab. The demo has restarted.";
  n.hidden = false;
}

const main = goWorker({
  onReady: async (m) => {
    $("version").textContent = m.version;
    $("kernel").textContent = m.kernel;
    $("status").textContent = "";
    lab.start(); // ready before the visitor chooses a model
    try {
      await main.call("loadDigit", { url: "models/mnist.onnx" });
      digitReady = true;
      setDigitButtons();
      if (pad.dirty) requestDigit();
    } catch (e) {
      showAnswer($("answer"), e.message, true);
    }
    if (textWanted) loadText();
  },
  onFail: () => {
    $("status").textContent = "";
    $("fail").hidden = false;
    $("retry").focus();
  },
  onCrash: () => {
    digitReady = false;
    setDigitButtons();
    showRestarted();
    startMain();
  },
  onProgress: (m) => onProgress(m),
});

function startMain() {
  $("fail").hidden = true;
  $("status").textContent = "Starting goonnx…";
  main.start();
}

// The lab starts once the main worker is ready. After a restart it loads
// the visitor's model again, so they can run it again.
let labLoad = Promise.resolve(); // the visitor's model loading again after a restart
const lab = goWorker({
  onReady: () => {
    if (ownBytes && ownReport) {
      labLoad = lab.call("loadModel", { model: ownBytes.slice(0) }).then(
        () => {},
        (e) => showAnswer($("own-message"), e.message, true),
      );
    }
    labReady();
  },
  onFail: () => {
    labReady(new Error("goonnx could not start for your model. Check your connection, then choose the file again."));
  },
  onCrash: () => {
    showRestarted();
    setRunning(false);
    lab.start();
  },
});

// whenLab resolves once the lab worker is ready to take requests.
let labWaiters = [];
function labReady(err) {
  const waiters = labWaiters;
  labWaiters = [];
  for (const w of waiters) (err ? w.reject(err) : w.resolve());
}
function whenLab() {
  if (lab.ready) return Promise.resolve();
  return new Promise((resolve, reject) => {
    labWaiters.push({ resolve, reject });
    lab.start();
  });
}

function onProgress(m) {
  if (m.what !== "text model") return;
  $("text-bar").max = m.total || 1;
  $("text-bar").value = m.loaded;
  $("text-progress-label").textContent = m.total
    ? `${(m.loaded / 1e6).toFixed(1)} of ${(m.total / 1e6).toFixed(1)} MB`
    : `${(m.loaded / 1e6).toFixed(1)} MB`;
}

function showAnswer(el, text, isError) {
  el.classList.toggle("error", !!isError);
  el.textContent = text;
}

function ms(x) {
  return x < 10 ? `${x.toFixed(1)} ms` : `${Math.round(x).toLocaleString("en")} ms`;
}

// ---------------------------------------------------------------- digit

let digitReady = false;
const canvas = $("pad");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const pad = { drawing: false, last: null, dirty: false, generation: 0, empty: true };

function setDigitButtons() {
  $("sample").disabled = !digitReady;
}

function buildBars() {
  const ol = $("bars");
  for (let d = 0; d < 10; d++) {
    const li = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = String(d);
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    track.append(fill);
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = "";
    li.append(label, track, pct);
    ol.append(li);
  }
}

function showBars(probs, best) {
  const items = $("bars").children;
  for (let d = 0; d < 10; d++) {
    const li = items[d];
    const p = probs ? probs[d] : 0;
    li.classList.toggle("best", probs !== null && d === best);
    li.querySelector(".fill").style.width = `${(p * 100).toFixed(1)}%`;
    li.querySelector(".pct").textContent = probs ? `${Math.round(p * 100)}%` : "";
  }
}

function clearPad() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  pad.generation++;
  pad.dirty = false;
  pad.empty = true;
  showBars(null);
  showAnswer($("answer"), "Draw a digit from 0 to 9.");
}

function padPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [((e.clientX - r.left) * canvas.width) / r.width, ((e.clientY - r.top) * canvas.height) / r.height];
}

function strokeTo(p) {
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  if (!pad.last) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], 10, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.moveTo(pad.last[0], pad.last[1]);
    ctx.lineTo(p[0], p[1]);
    ctx.stroke();
  }
  pad.last = p;
  pad.empty = false;
  requestDigit();
}

canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  pad.drawing = true;
  pad.last = null;
  strokeTo(padPoint(e));
});
canvas.addEventListener("pointermove", (e) => {
  if (!pad.drawing) return;
  e.preventDefault();
  const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of events.length ? events : [e]) strokeTo(padPoint(ev));
});
const endStroke = () => {
  pad.drawing = false;
  pad.last = null;
};
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);

// The newest drawing wins: while an answer is on its way, later drawing
// only marks the pad dirty, and one request follows when the answer lands.
function requestDigit() {
  pad.dirty = true;
  if (!digitReady || stats.digitInFlight > 0) return;
  sendDigit();
}

async function sendDigit() {
  pad.dirty = false;
  const gen = pad.generation;
  const { width: w, height: h } = canvas;
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) gray[i] = rgba[4 * i + 3]; // ink is opaque white
  stats.digitSent++;
  stats.digitInFlight++;
  stats.maxDigitInFlight = Math.max(stats.maxDigitInFlight, stats.digitInFlight);
  try {
    const r = await main.call("digit", { gray: gray.buffer, w, h }, [gray.buffer]);
    stats.digitAnswered++;
    if (gen === pad.generation && !pad.dirty) {
      if (!r) {
        showBars(null);
        showAnswer($("answer"), "Draw a digit from 0 to 9.");
      } else {
        showBars(r.probs, r.best);
        const a = $("answer");
        a.classList.remove("error");
        a.textContent = "";
        const b = document.createElement("strong");
        b.textContent = String(r.best);
        a.append(b, ` in ${ms(r.ms)}`);
      }
    }
  } catch (e) {
    if (gen === pad.generation) showAnswer($("answer"), e.message, true);
  } finally {
    stats.digitInFlight--;
  }
  if (pad.dirty && gen === pad.generation) sendDigit();
}

// Sample digits, loaded once when the page opens, so later use needs no
// network. Show me one waits for them if pressed sooner.
const samples = [];
let lastSample = -1;
let samplesPromise = null;
function preloadSamples() {
  if (!samplesPromise) {
    samplesPromise = Promise.all(
      Array.from({ length: 10 }, async (_, d) => {
        try {
          const blob = await (await fetch(`samples/digit-${d}.png`)).blob();
          samples[d] = await createImageBitmap(blob);
        } catch (e) {
          samples[d] = null;
        }
      }),
    );
  }
  return samplesPromise;
}

async function showSample() {
  await preloadSamples();
  const have = samples.map((s, d) => (s ? d : -1)).filter((d) => d >= 0 && d !== lastSample);
  if (!have.length) {
    showAnswer($("answer"), "The sample digits could not be loaded.", true);
    return;
  }
  const d = have[Math.floor(Math.random() * have.length)];
  lastSample = d;
  const img = samples[d];
  // The stored digit is white on black; the pad keeps ink in its alpha.
  const off = document.createElement("canvas");
  off.width = canvas.width;
  off.height = canvas.height;
  const o = off.getContext("2d");
  o.drawImage(img, 0, 0, off.width, off.height);
  const src = o.getImageData(0, 0, off.width, off.height);
  for (let i = 0; i < src.data.length; i += 4) {
    const v = src.data[i];
    src.data[i] = src.data[i + 1] = src.data[i + 2] = 255;
    src.data[i + 3] = v;
  }
  pad.generation++;
  ctx.putImageData(src, 0, 0);
  pad.empty = false;
  requestDigit();
}

$("clear").addEventListener("click", clearPad);
$("sample").addEventListener("click", showSample);

// ---------------------------------------------------------------- text

let textReady = false;

async function loadText() {
  textWanted = true;
  const btn = $("load-text");
  btn.disabled = true;
  btn.textContent = "Loading the text model…";
  $("text-progress").hidden = false;
  try {
    await main.call("loadText", { url: "models/text.bin" });
    textReady = true;
    btn.hidden = true;
    $("text-progress").hidden = true;
    $("text-body").hidden = false;
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "Load the text model, 11 MB";
    $("text-progress").hidden = true;
    $("text-body").hidden = false;
    showAnswer($("text-answer"), e.message, true);
  }
}

function drawTyped(text) {
  const c = document.createElement("canvas");
  const x = c.getContext("2d");
  const font = '32px system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif';
  x.font = font;
  c.width = Math.max(48, Math.ceil(x.measureText(text).width) + 16);
  c.height = 48;
  x.fillStyle = "#fff";
  x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = "#000";
  x.font = font;
  x.textBaseline = "middle";
  x.fillText(text, 8, 25);
  return c;
}

async function readPicture(c) {
  const shown = $("text-picture");
  shown.width = c.width;
  shown.height = c.height;
  shown.getContext("2d").drawImage(c, 0, 0);
  $("text-figure").hidden = false;
  const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  const rgba = new Uint8Array(data.buffer.slice(0));
  showAnswer($("text-answer"), "Reading…");
  try {
    const r = await main.call("text", { rgba: rgba.buffer, w: c.width, h: c.height }, [rgba.buffer]);
    const a = $("text-answer");
    a.classList.remove("error");
    a.textContent = "";
    if (!r.text) {
      a.textContent = `No text found, in ${ms(r.ms)}.`;
      return;
    }
    const q = document.createElement("strong");
    q.className = "read-text";
    q.textContent = r.text;
    a.append(q, document.createElement("br"), `Confidence ${Math.round(r.confidence * 100)}%, in ${ms(r.ms)}`);
  } catch (e) {
    showAnswer($("text-answer"), e.message, true);
  }
}

$("load-text").addEventListener("click", loadText);
$("read-typed").addEventListener("click", () => {
  const t = $("text-input").value.trim();
  if (!t) {
    showAnswer($("text-answer"), "Type some text first.", true);
    return;
  }
  readPicture(drawTyped(t));
});
$("text-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("read-typed").click();
});
$("text-photo").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = Math.min(1, 1600 / bmp.width, 400 / bmp.height);
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(bmp.width * scale));
    c.height = Math.max(1, Math.round(bmp.height * scale));
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    readPicture(c);
  } catch (err) {
    showAnswer($("text-answer"), "This file could not be opened as a picture.", true);
  }
});

// ---------------------------------------------------------------- own model

let ownReport = null;
let ownName = "";

async function chooseModel(file) {
  $("own-report").hidden = true;
  ownReport = null;
  ownBytes = null;
  $("own-result").textContent = "";
  if (file.size > MAX_MODEL_BYTES) {
    showAnswer($("own-message"), "This file is larger than 150 MB, the limit in this demo.", true);
    return;
  }
  showAnswer($("own-message"), "Reading the model…");
  const bytes = await file.arrayBuffer();
  try {
    await whenLab();
    const rep = await lab.call("loadModel", { model: bytes.slice(0) });
    ownBytes = bytes;
    ownReport = rep;
    ownName = file.name;
    showAnswer($("own-message"), "");
    showReport(rep);
  } catch (e) {
    showAnswer($("own-message"), e.message, true);
  }
}

// breakable returns text as nodes with a line-break opportunity after each
// _ . / : or -, so names like Plus214_Output_0 wrap between their parts
// rather than inside a word.
function breakable(text) {
  const f = document.createDocumentFragment();
  for (const part of String(text).split(/(?<=[_./:-])/)) {
    f.append(part, document.createElement("wbr"));
  }
  f.lastChild && f.lastChild.remove();
  return f;
}

function nameEl(tag, text) {
  const e = document.createElement(tag);
  e.className = "io-name";
  e.append(breakable(text));
  return e;
}

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

function showReport(rep) {
  $("own-title").textContent = ownName;
  const s = $("own-summary");
  s.textContent = "";
  const nOps = rep.ops.reduce((a, o) => a + o.count, 0);
  s.append(`${rep.params.toLocaleString("en")} parameters, ${nOps.toLocaleString("en")} operators`);
  if (rep.producer) s.append(`, made with ${rep.producer}`);
  s.append(". ");
  if (rep.supported) {
    s.append(el("span", "ok", "goonnx supports it."));
  } else {
    s.append(el("span", "no", `goonnx doesn't support ${rep.unsupported.join(", ")}, so it can't run this model.`));
  }

  const ins = $("own-inputs");
  ins.textContent = "";
  rep.inputs.forEach((io, i) => ins.append(inputBox(io, i, rep.supported)));
  if (!rep.inputs.length) ins.append(el("p", "io-type", "None"));

  const outs = $("own-outputs");
  outs.textContent = "";
  for (const io of rep.outputs) {
    const li = el("li");
    li.append(nameEl("span", io.name), " ", el("span", "io-type", `${io.type} [${io.shape.join(", ")}]`));
    outs.append(li);
  }

  const ops = $("own-ops");
  ops.textContent = "";
  const missing = new Set(rep.unsupported);
  for (const o of rep.ops) {
    const li = el("li", missing.has(o.op) ? "missing" : "", `${o.op} ${o.count}`);
    if (missing.has(o.op)) li.append(" (not supported)");
    ops.append(li);
  }

  const meta = $("own-meta");
  meta.textContent = "";
  for (const kv of rep.metadata) {
    const v = kv.value.length > 400 ? kv.value.slice(0, 400) + "…" : kv.value;
    meta.append(el("dt", "", kv.key), el("dd", "", v));
  }
  $("own-meta-box").hidden = rep.metadata.length === 0;

  $("run").hidden = !rep.supported;
  $("stop").hidden = true;
  $("own-report").hidden = false;
}

function inputBox(io, i, supported) {
  const box = el("div", "input-box");
  box.dataset.name = io.name;
  box.append(nameEl("div", io.name), el("div", "io-type", `${io.type} [${io.shape.join(", ")}]`));
  if (!supported) return box;

  const controls = el("div", "controls");
  const kind = el("select");
  kind.setAttribute("aria-label", `Values for ${io.name}`);
  const kinds = [["random", "Random values"], ["zeros", "Zeros"]];
  if (io.type === "float32" && io.dims.length === 4 && (io.dims[1] === 3 || io.dims[1] === -1)) kinds.push(["image", "An image"]);
  kinds.push(["npy", "A .npy file"]);
  for (const [v, t] of kinds) kind.append(new Option(t, v));
  kind.className = "kind";
  controls.append(kind);

  // Number boxes for sizes the model leaves open.
  const sizes = el("span", "sizes");
  io.dims.forEach((d, k) => {
    if (d > 0) return;
    const n = el("input");
    n.type = "number";
    n.min = "1";
    n.step = "1";
    n.value = "1";
    n.dataset.axis = String(k);
    n.setAttribute("aria-label", `${io.name} size ${k + 1} (${io.shape[k]})`);
    const l = el("label");
    l.append(`${io.shape[k]} `, n);
    sizes.append(l, " ");
  });
  controls.append(sizes);

  const file = el("input");
  file.type = "file";
  file.className = "file";
  file.hidden = true;
  file.setAttribute("aria-label", `File for ${io.name}`);
  const norm = el("select");
  norm.className = "norm";
  norm.hidden = true;
  norm.setAttribute("aria-label", `Scaling for ${io.name}`);
  for (const [v, t] of [["unit", "0 to 1"], ["imagenet", "ImageNet"], ["signed", "−1 to 1"]]) norm.append(new Option(t, v));
  const bgrLabel = el("label");
  bgrLabel.hidden = true;
  const bgr = el("input");
  bgr.type = "checkbox";
  bgr.className = "bgr";
  bgrLabel.append(bgr, " BGR");
  controls.append(file, norm, bgrLabel);

  kind.addEventListener("change", () => {
    const k = kind.value;
    file.hidden = !(k === "image" || k === "npy");
    file.accept = k === "image" ? "image/*" : ".npy";
    file.value = "";
    norm.hidden = bgrLabel.hidden = k !== "image";
    sizes.hidden = k === "image" || k === "npy";
  });
  box.append(controls);
  return box;
}

async function gatherInputs() {
  const inputs = {};
  const transfer = [];
  for (const box of $("own-inputs").querySelectorAll(".input-box")) {
    const io = ownReport.inputs.find((x) => x.name === box.dataset.name);
    const kind = box.querySelector(".kind").value;
    if (kind === "random" || kind === "zeros") {
      const shape = io.dims.map((d) => (d > 0 ? d : 1));
      for (const n of box.querySelectorAll(".sizes input")) shape[Number(n.dataset.axis)] = Number(n.value);
      inputs[io.name] = { kind, shape };
      continue;
    }
    const file = box.querySelector(".file").files[0];
    if (!file) throw new Error(`Choose a file for ${io.name}.`);
    if (kind === "npy") {
      const data = await file.arrayBuffer();
      inputs[io.name] = { kind, data };
      transfer.push(data);
      continue;
    }
    let bmp;
    try {
      bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch (e) {
      throw new Error(`${file.name} could not be opened as a picture.`);
    }
    const c = document.createElement("canvas");
    const scale = Math.min(1, 2048 / Math.max(bmp.width, bmp.height));
    c.width = Math.max(1, Math.round(bmp.width * scale));
    c.height = Math.max(1, Math.round(bmp.height * scale));
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    const data = new Uint8Array(c.getContext("2d").getImageData(0, 0, c.width, c.height).data.buffer.slice(0));
    inputs[io.name] = { kind, data: data.buffer, w: c.width, h: c.height, norm: box.querySelector(".norm").value, bgr: box.querySelector(".bgr").checked };
    transfer.push(data.buffer);
  }
  return { inputs, transfer };
}

function setRunning(on) {
  $("run").disabled = on;
  $("stop").hidden = !on;
}

async function runOwn() {
  const out = $("own-result");
  out.textContent = "";
  let req;
  try {
    req = await gatherInputs();
  } catch (e) {
    out.append(el("p", "answer error", e.message));
    return;
  }
  setRunning(true);
  out.append(el("p", "answer", "Running…"));
  try {
    await whenLab();
    await labLoad;
    const r = await lab.call("runModel", { inputs: req.inputs }, req.transfer);
    showResult(r);
  } catch (e) {
    out.textContent = "";
    out.append(el("p", "answer error", e.message));
  } finally {
    setRunning(false);
  }
}

function fmt(v) {
  if (!Number.isFinite(v)) return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : v.toPrecision(4);
}

function showResult(r) {
  const out = $("own-result");
  out.textContent = "";
  out.append(el("p", "answer", `Ran in ${ms(r.ms)}.`));
  const t = el("table", "result-table");
  const head = el("tr");
  for (const h of ["Output", "Shape", "First values", ""]) head.append(el("th", "", h));
  t.append(head);
  for (const o of r.outputs) {
    const tr = el("tr");
    tr.append(nameEl("td", o.name), el("td", "", `${o.type} [${o.shape.join(", ")}]`), el("td", "values", o.first.map(fmt).join(", ")));
    const td = el("td");
    const b = el("button", "", "Download .npy");
    b.type = "button";
    b.setAttribute("aria-label", `Download ${o.name} as .npy`);
    b.addEventListener("click", () => download(o.name));
    td.append(b);
    tr.append(td);
    t.append(tr);
  }
  const scroll = el("div", "table-scroll");
  scroll.append(t);
  out.append(scroll);
  if (r.ops.length) {
    const d = el("details");
    d.append(el("summary", "", "Time per operator"));
    const ul = el("ul", "ops");
    for (const o of r.ops) ul.append(el("li", "", `${o.op} ${ms(o.ms)}`));
    d.append(ul);
    out.append(d);
  }
}

async function download(name) {
  try {
    await whenLab();
    const bytes = await lab.call("output", { name });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
    a.download = `${name.replace(/[^\w.-]+/g, "_") || "output"}.npy`;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  } catch (e) {
    $("own-result").append(el("p", "answer error", e.message));
  }
}

// Stop ends the lab worker at once and starts a new one, which loads the
// visitor's model again. Digits and text carry on in the main worker.
function stopRun() {
  lab.stop("Stopped.");
  const out = $("own-result");
  out.textContent = "";
  out.append(el("p", "answer", "Stopped. Your model is still loaded, so you can run it again."));
  setRunning(false);
  lab.start();
}

$("own-file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) chooseModel(f);
});
$("run").addEventListener("click", runOwn);
$("stop").addEventListener("click", stopRun);

const drop = $("drop");
const ownSection = $("own");
ownSection.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("over");
});
ownSection.addEventListener("dragleave", () => drop.classList.remove("over"));
ownSection.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const f = e.dataTransfer.files[0];
  if (f) chooseModel(f);
});

// ---------------------------------------------------------------- chat
// SmolLM2 runs in its own worker, started when the visitor loads it, so a
// reply never holds up digits, text or their own model. The files come from
// Hugging Face at a pinned revision; Go checks their SHA-256.

const CHAT = {
  model: "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model_q4f16.onnx",
  tokenizer: "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json",
};
const CHAT_LOAD_LABEL = "Load the model, 118 MB";

let chatReady = false;
let chatBusy = false;
let chatReply = null; // the paragraph the current reply streams into
let chatStarted = null; // resolves when the chat worker is ready

const chat = goWorker({
  onReady: () => chatStarted && chatStarted.resolve(),
  onFail: () => chatStarted && chatStarted.reject(new Error("goonnx could not start for the chat model. Check your connection, then try again.")),
  onCrash: () => {
    chatReady = false;
    setChatBusy(false);
    $("chat-body").hidden = true;
    resetChatLoad();
    showAnswer($("chat-message"), "The chat model ran out of memory in this tab and was unloaded. Load it again to carry on.", true);
  },
  onProgress: (m) => {
    if (m.what !== "chat model") return;
    $("chat-bar").max = m.total || 1;
    $("chat-bar").value = m.loaded;
    $("chat-progress-label").textContent =
      m.loaded >= m.total && m.total
        ? "Getting the model ready…"
        : `${(m.loaded / 1e6).toFixed(0)} of ${((m.total || m.loaded) / 1e6).toFixed(0)} MB`;
  },
  onPiece: (m) => {
    if (!chatReply) return;
    chatReply.classList.remove("thinking");
    chatReply.textContent += m.piece;
  },
});

function startChatWorker() {
  if (chat.ready) return Promise.resolve();
  return new Promise((resolve, reject) => {
    chatStarted = { resolve, reject };
    chat.start();
  });
}

function resetChatLoad() {
  const btn = $("load-chat");
  btn.hidden = false;
  btn.disabled = false;
  btn.textContent = CHAT_LOAD_LABEL;
  $("chat-progress").hidden = true;
}

async function loadChat() {
  const btn = $("load-chat");
  btn.disabled = true;
  btn.textContent = "Loading the chat model…";
  showAnswer($("chat-message"), "");
  $("chat-bar").value = 0;
  $("chat-progress-label").textContent = "Starting…";
  $("chat-progress").hidden = false;
  try {
    await startChatWorker();
    await chat.call("loadChat", { url: CHAT.model, tokenizerUrl: CHAT.tokenizer });
    chatReady = true;
    btn.hidden = true;
    $("chat-progress").hidden = true;
    $("chat-body").hidden = false;
    $("chat-input").focus();
  } catch (e) {
    resetChatLoad();
    showAnswer($("chat-message"), e.message, true);
  }
}

function setChatBusy(busy) {
  chatBusy = busy;
  $("chat-send").disabled = busy;
  $("chat-stop").hidden = !busy;
}

async function sendChat() {
  const input = $("chat-input");
  const text = input.value.trim();
  if (!chatReady || chatBusy) return;
  if (!text) {
    showAnswer($("chat-message"), "Type a message first.", true);
    return;
  }
  showAnswer($("chat-message"), "");
  $("chat-log").hidden = false;
  $("chat-log").querySelector(".chat-you").textContent = text;
  chatReply = $("chat-log").querySelector(".chat-reply");
  chatReply.textContent = "";
  chatReply.classList.add("thinking");
  $("chat-stats").textContent = "";
  setChatBusy(true);
  try {
    const st = await chat.call("chat", { prompt: text });
    const first = st.tokens ? `, first after ${(st.firstMillis / 1000).toFixed(1)} s` : "";
    const rate = `${st.tokens} tokens${first}, ${st.perSecond.toFixed(1)} tokens a second in this browser, on one thread`;
    const why = st.reason === "stopped" ? "Stopped. " : st.reason === "limit" ? "Stopped at the length limit. " : "";
    $("chat-stats").textContent = why + rate;
  } catch (e) {
    showAnswer($("chat-message"), e.message, true);
  } finally {
    if (chatReply) chatReply.classList.remove("thinking");
    chatReply = null;
    setChatBusy(false);
  }
}

$("load-chat").addEventListener("click", loadChat);
$("chat-send").addEventListener("click", sendChat);
$("chat-stop").addEventListener("click", () => chat.post({ type: "cancel" }));
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendChat();
  }
});

// ---------------------------------------------------------------- speech
// Cohere Transcribe 2 Nano (Earshot's 4-bit conversion) runs in its own
// worker, like chat. Audio is turned into 16 kHz mono in the tab; nothing
// is uploaded. The microphone is asked for only when the visitor presses
// Record.

const SPEECH_REV = "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/9cc0018099d977756fb517f2f03c118a7661b661/";
const SPEECH = {
  encoder: SPEECH_REV + "encoder.onnx",
  encoderData: SPEECH_REV + "encoder.onnx.data",
  decoder: SPEECH_REV + "decoder.onnx",
  decoderData: SPEECH_REV + "decoder.onnx.data",
  tokenizer: "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/d99838e261282b5198596c33d7a106ca66230ff0/tokenizer.json",
};
const SPEECH_LOAD_LABEL = "Load the model, 293 MB";
const SPEECH_RATE = 16000;
const SPEECH_MAX_SECONDS = 30;
const SPEECH_PROMPT = "Record up to 30 seconds, or choose a file.";

let speechReady = false;
let speechBusy = false;
let speechStarted = null;
let speechClip = null; // Float32Array at 16 kHz
let speechOut = null; // the paragraph the transcript streams into
let recording = null; // { stream, ctx, node, chunks, length, timer, began }

const speech = goWorker({
  onReady: () => speechStarted && speechStarted.resolve(),
  onFail: () => speechStarted && speechStarted.reject(new Error("goonnx could not start for the speech model. Check your connection, then try again.")),
  onCrash: () => {
    speechReady = false;
    setSpeechBusy(false);
    $("speech-body").hidden = true;
    resetSpeechLoad();
    showAnswer($("speech-message"), "The speech model ran out of memory in this tab and was unloaded. Load it again to carry on.", true);
  },
  onProgress: (m) => {
    if (m.what !== "speech model") return;
    $("speech-bar").max = m.total || 1;
    $("speech-bar").value = m.loaded;
    $("speech-progress-label").textContent =
      m.loaded >= m.total && m.total
        ? "Getting the model ready…"
        : `${(m.loaded / 1e6).toFixed(0)} of ${((m.total || m.loaded) / 1e6).toFixed(0)} MB`;
  },
  onPiece: (m) => {
    if (!speechOut) return;
    speechOut.classList.remove("thinking");
    speechOut.textContent += m.piece;
  },
});

function startSpeechWorker() {
  if (speech.ready) return Promise.resolve();
  return new Promise((resolve, reject) => {
    speechStarted = { resolve, reject };
    speech.start();
  });
}

function resetSpeechLoad() {
  const btn = $("load-speech");
  btn.hidden = false;
  btn.disabled = false;
  btn.textContent = SPEECH_LOAD_LABEL;
  $("speech-progress").hidden = true;
}

async function loadSpeech() {
  const btn = $("load-speech");
  btn.disabled = true;
  btn.textContent = "Loading the speech model…";
  showAnswer($("speech-message"), "");
  $("speech-bar").value = 0;
  $("speech-progress-label").textContent = "Starting…";
  $("speech-progress").hidden = false;
  try {
    await startSpeechWorker();
    await speech.call("loadTranscribe", { urls: SPEECH });
    speechReady = true;
    btn.hidden = true;
    $("speech-progress").hidden = true;
    $("speech-body").hidden = false;
    $("speech-record").focus();
  } catch (e) {
    resetSpeechLoad();
    showAnswer($("speech-message"), e.message, true);
  }
}

function seconds(n) {
  return `${n.toFixed(1)} s`;
}

function setSpeechBusy(busy) {
  speechBusy = busy;
  $("speech-go").disabled = busy || !speechClip || !!recording;
  $("speech-stop").hidden = !busy;
  $("speech-record").disabled = busy;
  $("speech-file").disabled = busy;
}

// useClip keeps 16 kHz mono samples for Transcribe. note is shown beside
// the clip's length, such as the 30-second cut.
function useClip(pcm, label, note) {
  speechClip = pcm;
  $("speech-clip-label").textContent = `${label}, ${seconds(pcm.length / SPEECH_RATE)}`;
  showAnswer($("speech-message"), note || "");
  $("speech-text").textContent = "";
  $("speech-stats").textContent = "";
  setSpeechBusy(false);
}

// toSpeechRate mixes an AudioBuffer down to mono and resamples it to 16 kHz,
// keeping the first 30 seconds.
async function toSpeechRate(buf) {
  const secs = Math.min(buf.duration, SPEECH_MAX_SECONDS);
  const length = Math.max(1, Math.round(secs * SPEECH_RATE));
  const off = new OfflineAudioContext(1, length, SPEECH_RATE);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const out = await off.startRendering();
  return out.getChannelData(0).slice();
}

async function chooseAudio(file) {
  if (!file || speechBusy) return;
  stopRecording(false);
  try {
    const ctx = new AudioContext();
    let buf;
    try {
      buf = await ctx.decodeAudioData(await file.arrayBuffer());
    } finally {
      ctx.close();
    }
    const cut = buf.duration > SPEECH_MAX_SECONDS + 0.05;
    useClip(await toSpeechRate(buf), file.name, cut ? "Only the first 30 seconds are transcribed." : "");
  } catch (e) {
    showAnswer($("speech-message"), "This browser could not read that audio file. Try a WAV, MP3 or other common format.", true);
  }
}

async function startRecording() {
  if (speechBusy) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
  } catch (e) {
    showAnswer($("speech-message"), "The microphone isn't available. Allow it in the browser, or choose an audio file instead.", true);
    return;
  }
  const ctx = new AudioContext();
  const source = ctx.createMediaStreamSource(stream);
  // ScriptProcessor is old but needs no extra module file, and a 30-second
  // clip is small.
  const node = ctx.createScriptProcessor(4096, 1, 1);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  const rec = { stream, ctx, node, chunks: [], length: 0, began: performance.now() };
  node.onaudioprocess = (e) => {
    if (recording !== rec) return;
    const data = e.inputBuffer.getChannelData(0);
    rec.chunks.push(data.slice());
    rec.length += data.length;
    let sum = 0;
    for (const v of data) sum += v * v;
    $("speech-level").value = Math.min(1, Math.sqrt(sum / data.length) * 4);
    if (rec.length >= SPEECH_MAX_SECONDS * ctx.sampleRate) stopRecording(true);
  };
  source.connect(node);
  node.connect(mute);
  mute.connect(ctx.destination);
  recording = rec;
  rec.timer = setInterval(() => {
    const t = (performance.now() - rec.began) / 1000;
    $("speech-clip-label").textContent = `Recording… ${seconds(Math.min(t, SPEECH_MAX_SECONDS))} of 30 s`;
  }, 200);
  speechClip = null;
  $("speech-text").textContent = "";
  $("speech-stats").textContent = "";
  showAnswer($("speech-message"), "");
  $("speech-level").hidden = false;
  $("speech-clip-label").textContent = "Recording…";
  $("speech-record").textContent = "Stop recording";
  setSpeechBusy(false);
}

// stopRecording ends a recording; with keep, the audio becomes the clip.
async function stopRecording(keep) {
  const rec = recording;
  if (!rec) return;
  recording = null;
  clearInterval(rec.timer);
  rec.node.onaudioprocess = null;
  rec.stream.getTracks().forEach((t) => t.stop());
  $("speech-level").hidden = true;
  $("speech-record").textContent = "Record";
  const rate = rec.ctx.sampleRate;
  rec.ctx.close();
  if (!keep || rec.length === 0) {
    $("speech-clip-label").textContent = SPEECH_PROMPT;
    setSpeechBusy(false);
    return;
  }
  const buf = new AudioBuffer({ length: rec.length, numberOfChannels: 1, sampleRate: rate });
  let at = 0;
  for (const c of rec.chunks) {
    buf.copyToChannel(c, 0, at);
    at += c.length;
  }
  useClip(await toSpeechRate(buf), "Recording");
}

async function transcribe() {
  if (!speechReady || speechBusy || !speechClip) return;
  showAnswer($("speech-message"), "");
  speechOut = $("speech-text");
  speechOut.textContent = "";
  speechOut.classList.add("thinking");
  $("speech-stats").textContent = "";
  setSpeechBusy(true);
  const mode = document.querySelector('input[name="speech-mode"]:checked').value;
  try {
    const st = await speech.call("transcribe", { pcm: speechClip.slice(), language: $("speech-language").value, mode });
    const why = st.reason === "stopped" ? "Stopped. " : st.reason === "limit" ? "Stopped at the length limit. " : "";
    $("speech-stats").textContent = `${why}${seconds(st.audioSeconds)} of audio in ${seconds(st.millis / 1000)} in this browser, on one thread`;
  } catch (e) {
    showAnswer($("speech-message"), e.message, true);
  } finally {
    if (speechOut) speechOut.classList.remove("thinking");
    speechOut = null;
    setSpeechBusy(false);
  }
}

$("load-speech").addEventListener("click", loadSpeech);
$("speech-record").addEventListener("click", () => (recording ? stopRecording(true) : startRecording()));
$("speech-file").addEventListener("change", (e) => {
  chooseAudio(e.target.files[0]);
  e.target.value = "";
});
$("speech-go").addEventListener("click", transcribe);
$("speech-stop").addEventListener("click", () => {
  speech.post({ type: "cancel" });
  // Go hears Stop between tokens. The encoder reads the whole clip in one
  // step first, which can take most of a minute for a long clip.
  if (speechBusy && speechOut && speechOut.textContent === "") {
    $("speech-stats").textContent = "Stopping once the audio has been read…";
  }
});

// ---------------------------------------------------------------- start

$("retry").addEventListener("click", startMain);
buildBars();
setDigitButtons();
preloadSamples();
startMain();
