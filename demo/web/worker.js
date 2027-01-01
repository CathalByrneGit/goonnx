// The goonnx demo's Web Worker. It runs the Go program (compiled to
// WebAssembly), fetches models, and passes one request at a time to Go.
// The page downloads the program once and sends it to each worker it starts.
//
// page -> worker  {type:"start", program} first, then {id, op, args}
//                 {type:"cancel"} stops a chat reply or transcript between tokens
// worker -> page  {type:"ready", version, kernel}
//                 {type:"progress", what, loaded, total}
//                 {type:"piece", id, piece}     (chat or transcript text, before the result)
//                 {type:"result", id, value} | {type:"error", id, message}
//                 {type:"stopped", message}
"use strict";

importScripts("wasm_exec.js");

let stopped = false;
let busy = null; // the request Go is working on
const queue = [];
let goReady = false;

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

function stop(message) {
  if (stopped) return;
  stopped = true;
  const waiting = busy ? [busy, ...queue] : queue.slice();
  queue.length = 0;
  busy = null;
  for (const r of waiting) post({ type: "error", id: r.id, message: "The demo stopped." });
  post({ type: "stopped", message });
}

// fetchBytes downloads a file, reporting progress, and unpacks it if it is
// still gzipped (the server may already have unpacked it).
async function fetchBytes(url, what) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status}).`);
  const total = Number(res.headers.get("Content-Length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    post({ type: "progress", what, loaded, total: Math.max(total, loaded) });
  }
  let bytes = new Uint8Array(loaded);
  let at = 0;
  for (const p of parts) {
    bytes.set(p, at);
    at += p.length;
  }
  if (bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
}

// Go calls this with every answer.
self.goonnxReply = (msg) => {
  if (msg.type === "ready") {
    goReady = true;
    post(msg);
    next();
    return;
  }
  if (!busy || msg.id !== busy.id) return;
  if (msg.type === "piece") {
    post(msg);
    return;
  }
  busy = null;
  const transfer = msg.value instanceof Uint8Array ? [msg.value.buffer] : [];
  post(msg, transfer);
  next();
};

async function next() {
  if (stopped || busy || !goReady || queue.length === 0) return;
  busy = queue.shift();
  const { id, op, args } = busy;
  try {
    // The worker downloads the bundled models itself, so it can report progress.
    if ((op === "loadDigit" || op === "loadText") && args && args.url) {
      const model = await fetchBytes(args.url, op === "loadText" ? "text model" : "digit model");
      if (stopped) return;
      self.goonnxRequest(id, op, { model });
    } else if (op === "loadChat" && args && args.url) {
      const model = await fetchBytes(args.url, "chat model");
      const tokenizer = await fetchBytes(args.tokenizerUrl, "chat tokenizer");
      if (stopped) return;
      self.goonnxRequest(id, op, { model, tokenizer });
    } else if (op === "loadTranscribe" && args && args.urls) {
      // The encoder's weights are most of the download; the rest are small.
      const u = args.urls;
      const encoderData = await fetchBytes(u.encoderData, "speech model");
      const files = { encoderData };
      for (const [key, url] of [["encoder", u.encoder], ["decoder", u.decoder], ["decoderData", u.decoderData], ["tokenizer", u.tokenizer]]) {
        files[key] = await fetchBytes(url, "speech files");
        if (stopped) return;
      }
      if (stopped) return;
      self.goonnxRequest(id, op, files);
    } else if (op === "transcribe" && args && args.pcm) {
      const pcm = args.pcm;
      self.goonnxRequest(id, op, { pcm: new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength), language: args.language || "", mode: args.mode || "verbatim" });
    } else {
      self.goonnxRequest(id, op, args || {});
    }
  } catch (e) {
    if (busy && busy.id === id) {
      busy = null;
      post({ type: "error", id, message: String((e && e.message) || e) });
      next();
    }
  }
}

self.onmessage = (e) => {
  const r = e.data;
  if (r && r.type === "cancel") {
    if (goReady && self.goonnxCancel) self.goonnxCancel();
    return;
  }
  if (r && r.type === "start") {
    start(r.program).catch((err) => stop(`The demo could not start: ${(err && err.message) || err}`));
    return;
  }
  if (stopped) {
    post({ type: "error", id: r.id, message: "The demo stopped." });
    return;
  }
  queue.push(r);
  next();
};

async function start(bytes) {
  const go = new Go();
  const { instance } = await WebAssembly.instantiate(bytes, go.importObject);
  // go.run settles when the Go program ends: after a crash or running out of memory.
  go.run(instance).then(
    () => stop("The Go program ended."),
    (e) => stop(String((e && e.message) || e)),
  );
}

self.addEventListener("error", (e) => stop(String(e.message || e)));
self.addEventListener("unhandledrejection", (e) => stop(String((e.reason && e.reason.message) || e.reason)));
